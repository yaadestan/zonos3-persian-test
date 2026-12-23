# From the Hugging Face Space Zyphra/ZONOS3-Small (Apache-2.0), revision 95a0e327: runtime.py; changes: imports; the language model class is a parameter; no CUDA default.
"""The chat page's requests on ZONOS3-Small: ``parse`` reads one in the web process, ``Runtime.run`` generates it on the
GPU.

A request is an OpenAI-style chat completion whose ``stage_params.preprocessing`` names the task (``tts``, ``asr``,
``translate``, ``chat``) and its options, as the SGLang server behind the original page reads it.
"""

from __future__ import annotations

import base64
import binascii
import collections
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .loudness import LoudnessOptions, StreamingLoudnessNormalizer, loudness_options
from .portable_lm import PortableLM, Prompt
from zonos3 import program, prompt, safetensors, tags
from zonos3.audio import decode_any, resample
from zonos3.codec.codec import EXTERNAL_SAMPLES_PER_FRAME, Zonos3CodecDecoder
from zonos3.config import FRAME_RATE, SAMPLE_RATE
from zonos3.refcomp import refcomp_rows
from zonos3.tokenizer import SuperBPE
from zonos3.wave_encoder import load_wave_encoder

TASKS = ("tts", "asr", "translate", "chat")
GUIDANCE = ("reference_cfg", "instruction_cfg", "tag_cfg")
MAX_GUIDANCE = 5.0
MAX_TEXT_CHARACTERS = 4000
MAX_CLIP_SECONDS = 300.0
MAX_REFERENCE_CLIP_SECONDS = 60.0
MAX_REFERENCE_SECONDS = 240.0
MIN_CLIP_SECONDS = 0.5
MAX_AUDIO_SECONDS = 120.0  # generated audio of one request
MAX_TEXT_TOKENS = 4096
# The release's defaults (zonos3.sampling.AUDIO_DEFAULT): with the original page's hotter ones, 12 of 96 replies to a
# spoken turn ran on in silence, with these none did.
SPEECH_SAMPLING = {"temperature": 0.75, "top_k": 80, "top_p": 0.69, "repetition_penalty": 2.4}
TEXT_SAMPLING = {"temperature": 0.0, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.0}
PENALTY_WINDOW, PENALTY_CODEBOOKS = 96, 6
# The codec decodes a stream in windows with this much left context: past it, a window differs from the whole clip's
# decode by as much as two bf16 decodes of different lengths do (39 dB against 40-43 dB).
CODEC_CONTEXT_FRAMES = 300
FIRST_CHUNK_FRAMES, MAX_CHUNK_FRAMES = 3, 30
BRACKET_TAG = re.compile(r"\[[^\[\]\n]{1,60}\]")


# ----------------------------------------------------------------------------------------------------- requests
@dataclass(kw_only=True)
class Job:
    """A request, read and checked; its audio is mono float32 at 44.1 kHz."""

    task: str
    text: str = ""
    turns: list[tuple[str, list]] = field(default_factory=list)  # chat: (role, texts and clips in order)
    system: str | None = None
    clip: np.ndarray | None = None
    voices: list[list[tuple[np.ndarray, str]]] = field(default_factory=list)  # a voice's clips with their transcripts
    descriptions: list[str] = field(default_factory=list)
    guidance: dict[str, float] = field(default_factory=dict)
    pauses: bool = False
    speaker_labels: bool = False
    target_language: str = "English"
    max_tokens: int | None = None
    sampling: dict[str, float] = field(default_factory=dict)
    seed: int | None = None
    loudness: LoudnessOptions | None = None

    @property
    def makes_audio(self) -> bool:
        return self.task == "tts"

    def gpu_seconds(self) -> float:
        """Generous estimate of the GPU time it takes on an ``xlarge`` slice."""
        clips = [c for _, parts in self.turns for c in parts if not isinstance(c, str)]
        clips += [c for voice in self.voices for c, _ in voice]
        heard = sum(len(c) for c in clips + ([] if self.clip is None else [self.clip])) / SAMPLE_RATE
        if self.makes_audio:
            rows = FRAME_RATE * min(3 + len(self.text) / 10, MAX_AUDIO_SECONDS)
        else:
            rows = min(self.max_tokens or 400, 400 if self.task == "chat" else 40 + 5 * heard)
        return 4 + 0.05 * heard + rows * (0.035 + 0.02 * len(self.guidance))


def _number(options: Mapping, name: str, low: float, high: float) -> float | None:
    value = options.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low:g} to {high:g}")
    return float(value)


def _clip(data: object, max_seconds: float = MAX_CLIP_SECONDS) -> np.ndarray:
    if not isinstance(data, str) or not data:
        raise ValueError("an audio clip must be base64 data")
    try:
        raw = base64.b64decode(data.partition(",")[2] if data.startswith("data:") else data, validate=True)
    except binascii.Error as exc:
        raise ValueError("an audio clip is not valid base64") from exc
    wave, rate = decode_any(raw)
    if wave.numel() < MIN_CLIP_SECONDS * rate:
        raise ValueError(f"an audio clip is shorter than {MIN_CLIP_SECONDS:g} s")
    return resample(wave[: int(max_seconds * rate)], rate, SAMPLE_RATE).numpy()


def _parts(content: object) -> list:
    """The texts and clips of a message, in order."""
    if isinstance(content, str):
        return [content] if content else []
    if not isinstance(content, list):
        raise ValueError("a message's content must be text or a list of parts")
    parts = []
    for part in content:
        kind = part.get("type") if isinstance(part, Mapping) else None
        if kind == "text":
            if part.get("text"):
                parts.append(str(part["text"]))
        elif kind == "input_audio":
            parts.append(_clip((part.get("input_audio") or {}).get("data")))
        else:
            raise ValueError("a content part must be text or input_audio")
    return parts


def parse(body: Mapping) -> Job:
    """The job of a chat completion request; ``ValueError`` says what is wrong with it."""
    stages = body.get("stage_params") or {}
    options = stages.get("preprocessing") or {}
    task = options.get("task", "chat")
    if task not in TASKS:
        raise ValueError(f"task must be one of {', '.join(TASKS)}")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, Mapping) for m in messages):
        raise ValueError("messages must be a non-empty list")
    job = Job(task=task)
    if task == "chat":
        for message in messages:
            role, parts = message.get("role"), _parts(message.get("content"))
            if role == "system":
                job.system = " ".join(p for p in parts if isinstance(p, str))
            elif role in ("user", "assistant"):
                job.turns.append((role, parts))
            else:
                raise ValueError("a message's role must be system, user or assistant")
        if not job.turns or job.turns[-1][0] != "user" or not job.turns[-1][1]:
            raise ValueError("the last message must be the user's, with text or audio")
        size = sum(len(p) for _, parts in job.turns for p in parts if isinstance(p, str))
    else:
        parts = _parts(messages[-1].get("content"))
        job.text = " ".join(p for p in parts if isinstance(p, str)).strip()
        job.clip = next((p for p in parts if not isinstance(p, str)), None)
        size = len(job.text)
        if task in ("asr", "translate") and job.clip is None:
            raise ValueError("attach the audio to transcribe or translate")
        if task == "tts":  # its tags as trained ([laughs] -> [Laughter]), as zonos3.engine.Engine.speak prepares it
            job.text = prompt.drop_enclosing_quote(prompt.drop_short_pauses(tags.normalize(job.text)))
            if not job.text:
                raise ValueError("the request has no text to speak")
    if size > MAX_TEXT_CHARACTERS * (4 if job.turns else 1):
        raise ValueError(f"the text is longer than {MAX_TEXT_CHARACTERS} characters")

    if task == "tts":
        by_speaker: dict[int, list] = {}
        for index, reference in enumerate(options.get("references") or [], 1):
            clip = _clip(reference.get("data"), MAX_REFERENCE_CLIP_SECONDS)
            by_speaker.setdefault(int(reference.get("speaker", index)), []).append((clip, (reference.get("text") or "").strip()))
        if sorted(by_speaker) != list(range(1, len(by_speaker) + 1)) or len(by_speaker) > 16:
            raise ValueError("references must cover speakers 1 to at most 16, without gaps")
        job.voices = [by_speaker[k] for k in sorted(by_speaker)]
        if sum(len(c) for voice in job.voices for c, _ in voice) > MAX_REFERENCE_SECONDS * SAMPLE_RATE:
            raise ValueError(f"the voice clips are longer than {MAX_REFERENCE_SECONDS:g} s together")
        job.descriptions = [str(d) for d in options.get("descriptions") or [] if str(d).strip()]
        for name in GUIDANCE:
            scale = _number(options, name, 1.0, MAX_GUIDANCE)
            if scale is not None and scale > 1.0:
                job.guidance[name] = scale
    job.pauses = bool(options.get("pauses"))
    job.speaker_labels = bool(options.get("speaker_labels"))
    if task == "asr" and job.pauses and job.speaker_labels:
        raise ValueError("speaker labels and pause marks cannot be combined; turn one of them off")
    job.target_language = str(options.get("target_language") or "English")[:60]
    limit = MAX_AUDIO_SECONDS * FRAME_RATE if job.makes_audio else MAX_TEXT_TOKENS
    if (max_tokens := _number(body, "max_tokens", 1, 1e9)) is not None:
        job.max_tokens = int(min(max_tokens, limit))
    ranges = {"temperature": (0.0, 5.0), "top_p": (0.01, 1.0), "top_k": (1, 50000), "repetition_penalty": (1.0, 10.0)}
    for name, (low, high) in ranges.items():
        if (value := _number(body, name, low, high)) is not None:
            job.sampling[name] = value
    if (seed := _number(body, "seed", 0, 2**63 - 1)) is not None:
        job.seed = int(seed)
    job.loudness = loudness_options(
        (stages.get("vocoder") or {}).get("loudness_normalization"), param="loudness_normalization"
    )
    return job


# ------------------------------------------------------------------------------------------------------ sampling
class Sampler:
    """Draws rows as ``zonos3.kernels.sample`` does, without its cap of 128 candidates."""

    def __init__(self, defaults: Mapping[str, float], overrides: Mapping[str, float], seed: int | None, device):
        chosen = {**defaults, **overrides}
        self.temperature, self.top_p = chosen["temperature"], chosen["top_p"]
        self.top_k, self.penalty = int(chosen["top_k"]), chosen["repetition_penalty"]
        self.device = device
        self.generator = torch.Generator()
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)
        self.recent: collections.deque[list[int]] = collections.deque(maxlen=PENALTY_WINDOW)

    def audio(self, logits: torch.Tensor, scales: list[float], allow_end: torch.Tensor) -> list[int]:
        """A row of 10 codes from capped logits [B, 10, 4098]: the request's, pushed away from each twin's."""
        x = logits[0]
        for scale, twin in zip(scales, logits[1:]):
            x = x + (scale - 1.0) * (logits[0] - twin)
        x = x[:, : program.AUDIO_PAD].clone()
        x[:, program.EOA].masked_fill_(~allow_end.to(self.device), -math.inf)
        if self.penalty != 1.0 and self.recent:
            recent = torch.tensor(list(self.recent), device=self.device).t()  # [6, rows]
            seen = torch.zeros_like(x[:PENALTY_CODEBOOKS], dtype=torch.bool).scatter_(1, recent, True)
            seen[:, program.EOA] = False
            head = x[:PENALTY_CODEBOOKS]
            x[:PENALTY_CODEBOOKS] = torch.where(seen, torch.where(head > 0, head / self.penalty, head * self.penalty), head)
        codes = self._draw(x, self._uniforms()[:10])
        self.recent.append(codes[:PENALTY_CODEBOOKS])
        return codes

    def text(self, logits: torch.Tensor, mask: torch.Tensor) -> int:
        return self._draw(logits.masked_fill(~mask, -math.inf)[None], self._uniforms()[10:])[0]

    def _uniforms(self) -> torch.Tensor:
        return torch.rand(11, generator=self.generator)

    def _draw(self, x: torch.Tensor, u: torch.Tensor) -> list[int]:
        if self.temperature <= 0:
            return x.argmax(-1).tolist()
        values, ids = (x / self.temperature).topk(min(self.top_k, x.shape[-1]), dim=-1)
        p = torch.softmax(values, dim=-1)
        keep = p.cumsum(-1) - p <= self.top_p
        keep[:, 0] = True
        p = p * keep
        reach = p.cumsum(-1)
        hit = reach > u.to(self.device)[:, None] * reach[:, -1:]
        # The first candidate past the draw; the likeliest one if rounding leaves none.
        return ids.gather(1, hit.int().argmax(-1, keepdim=True))[:, 0].tolist()


# -------------------------------------------------------------------------------------------------- audio output
class CodecStream:
    """Decodes a stream's frames in growing chunks. The last frame's samples wait for the frame after it."""

    def __init__(self, decoder: Zonos3CodecDecoder, device, loudness: LoudnessOptions | None, first_chunk: int):
        self.decoder, self.device = decoder, device
        self.gain = 10.0 ** (-decoder.headroom_db / 20.0)
        self.normalizer = None if loudness is None else StreamingLoudnessNormalizer(SAMPLE_RATE, loudness)
        self.codes = torch.empty(0, program.N_CODEBOOKS, dtype=torch.int64)
        self.sent = 0
        self.chunk = first_chunk

    def push(self, codes: torch.Tensor) -> bytes:
        self.codes = torch.cat((self.codes, codes.long()))
        ready = len(self.codes) - 1
        if ready - self.sent < self.chunk:
            return b""
        self.chunk = min(2 * self.chunk, MAX_CHUNK_FRAMES)
        return self._decode(ready, is_final=False)

    def finish(self) -> bytes:
        return self._decode(len(self.codes), is_final=True)

    def _decode(self, stop: int, *, is_final: bool) -> bytes:
        samples = np.zeros(0, dtype=np.float32)
        if stop > self.sent:
            first = max(self.sent - CODEC_CONTEXT_FRAMES, 0)
            codes = self.codes[first:].t()[None].to(self.device)
            wave = self.decoder.synthesize(self.decoder.decode_trunk(codes))[0]
            span = slice((self.sent - first) * EXTERNAL_SAMPLES_PER_FRAME, (stop - first) * EXTERNAL_SAMPLES_PER_FRAME)
            samples = (wave[span] * self.gain).float().cpu().numpy()
            self.sent = stop
        if self.normalizer is not None:
            samples = self.normalizer.process(samples, is_final=is_final)
        return (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()


# ------------------------------------------------------------------------------------------------------- runtime
def without_tags(text: str) -> str:
    """``text`` without its bracket tags: the prompt that tag guidance moves away from."""
    stripped = re.sub(r"[ \t]{2,}", " ", BRACKET_TAG.sub(" ", text))
    return re.sub(r" +([,.!?;:])", r"\1", stripped).strip()


class Runtime:
    """Every model on one device. Built in the main process, where ZeroGPU emulates CUDA: tensors are made on the CPU
    and moved last; ``run`` is for GPU workers."""

    def __init__(self, artifact: str | Path, device: str | torch.device, model: type[PortableLM] = PortableLM):
        artifact, self.device = Path(artifact), torch.device(device)
        self.lm = model.load(artifact, self.device)
        self.cfg = self.lm.cfg
        self.tokenizer = SuperBPE.load(artifact / "tokenizer.json")
        with safetensors.open(artifact / "refcomp.safetensors") as file:
            self.refcomp = {name: file.read(name).to(self.device) for name in file.keys()}
        self.wave_encoder = load_wave_encoder(artifact / json.loads((artifact / "config.json").read_text())["model"]["wave_encoder"],
                                              self.device)
        self.decoder = Zonos3CodecDecoder.from_artifact(artifact, "cpu").to(self.device)
        self._masks: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------------------------------------- audio in
    def _latents(self, wave: np.ndarray) -> torch.Tensor:
        return self.wave_encoder.encode(torch.from_numpy(wave))

    def _voice(self, clips: list[tuple[np.ndarray, str]]) -> SimpleNamespace:
        """One reference from a voice's clips, with a transcript if each has one. A clip's last frame covers the padding
        after its final sample and reads as the audio ending: a clip followed by another loses it."""
        latents = [self._latents(wave) for wave, _ in clips]
        transcripts = [text for _, text in clips]
        return SimpleNamespace(
            codes=torch.cat([x[:-1] for x in latents[:-1]] + latents[-1:]),
            transcript=" ".join(transcripts) if all(transcripts) else None,
        )

    # -------------------------------------------------------------------------------------------------- prompts
    def _speech(self, job: Job) -> tuple[list[list], program.Program, list[float]]:
        voices = [self._voice(clips) for clips in job.voices]
        max_frames = min(program.chunk_max_frames(job.text), int(MAX_AUDIO_SECONDS * FRAME_RATE))
        max_frames = min(max_frames, job.max_tokens or max_frames)

        def build(text, voices, descriptions):
            return prompt.tts(self.tokenizer, text, voices=voices, instructions=descriptions, pauses=job.pauses,
                              max_frames=max_frames, x_tts=self.cfg.refcomp_x_tts)

        full = build(job.text, voices, job.descriptions)
        twins = {
            "reference_cfg": (job.text, [], job.descriptions) if voices else None,
            "instruction_cfg": (job.text, voices, []) if job.descriptions else None,
            "tag_cfg": (without_tags(job.text), voices, job.descriptions) if BRACKET_TAG.search(job.text) else None,
        }
        guided = [(job.guidance[name], twin) for name, twin in twins.items() if twin is not None and name in job.guidance]
        return [full.ops] + [build(*twin).ops for _, twin in guided], full.program, [scale for scale, _ in guided]

    def _plan(self, job: Job) -> tuple[list[list], program.Program, list[float]]:
        """The prompts (the request's, then its twins'), the program that generates after them, and the twins' scales."""
        tok, x_user = self.tokenizer, self.cfg.x_user
        if job.task == "tts":
            return self._speech(job)
        if job.task == "chat":
            turns = [
                prompt.ChatTurn(role, tuple(p if isinstance(p, str) else self._latents(p) for p in parts))
                for role, parts in job.turns
            ]
            built = prompt.chat(tok, turns, job.task, job.max_tokens or 1024, job.system, x_user=x_user)
        else:
            wanted = [job.text] if job.text else []
            if job.task == "translate":
                wanted.insert(0, prompt.TRANSLATE_INSTRUCTION.format(language=job.target_language))
            wanted = prompt.asr_instructions(tok, wanted, job.speaker_labels, None, job.pauses)
            tokens = job.max_tokens or int(64 + 12 * len(job.clip) / SAMPLE_RATE)
            built = prompt.asr(tok, self._latents(job.clip), wanted, job.pauses, tokens, x_user=x_user)
        return [built.ops], built.program, []

    def _rows(self, ops: list) -> Prompt:
        rows = prompt.build_rows(ops)
        if not rows.ctx:
            return Prompt(rows.tokens)
        context = refcomp_rows(self.refcomp, [(s.codes, s.x) for s in rows.ctx], self.cfg, self.device, rope=self.lm.rope)
        return Prompt(rows.tokens, context, torch.cat([torch.arange(s.row, s.row + s.rows) for s in rows.ctx]))

    def _mask(self, name: str) -> torch.Tensor:
        if name not in self._masks:
            self._masks[name] = program.text_mask(name).to(self.device)
        return self._masks[name]

    # ------------------------------------------------------------------------------------------------ generation
    @torch.inference_mode()
    def run(self, job: Job, emit: Callable[[str, object], None], should_stop: Callable[[], bool]) -> dict:
        """Generate, handing over ``("text", str)`` and ``("audio", 16-bit PCM)`` as they come; returns the finish reason
        and usage. ``should_stop`` is asked before every row: what was made until then is kept."""
        prompts, plan, scales = self._plan(job)
        prompts = [self._rows(ops) for ops in prompts]
        length = max(int(p.tokens.shape[0]) for p in prompts)
        capacity = min(plan.max_tokens if isinstance(plan, program.TextOnce) else plan.max_rows, self.cfg.max_seqlen - length)
        if capacity < 1:
            raise ValueError(f"the request takes {length} rows; the model reads at most {self.cfg.max_seqlen}")
        defaults = SPEECH_SAMPLING if job.makes_audio else TEXT_SAMPLING
        # The text defaults' top-k and top-p stand: the page's settings are for audio codes.
        overrides = job.sampling if job.makes_audio else {k: v for k, v in job.sampling.items() if k == "temperature"}
        sampler = Sampler(defaults, overrides, job.seed, self.device)
        # Each twin slows the stream down: the page then starts playing with more in hand.
        first_chunk = FIRST_CHUNK_FRAMES * len(prompts)
        stream = CodecStream(self.decoder, self.device, job.loudness, first_chunk) if job.makes_audio else None

        state, hidden = self.lm.start(prompts, capacity)
        reason, room = "length", capacity
        while True:
            if should_stop():
                break
            if plan.mode is program.Mode.AUDIO:
                force, allow = plan.audio_controls()
                codes = sampler.audio(self.lm.audio_logits(hidden), scales, allow)
                events = plan.on_audio([f if f >= 0 else c for f, c in zip(force.tolist(), codes)])
            else:
                mask, _ = plan.text_controls()
                events = plan.on_text(sampler.text(self.lm.text_logits(hidden[:1])[0], self._mask(mask)))
            finished = None
            for event in events:
                if isinstance(event, program.Frames):
                    if pcm := stream.push(event.codes):
                        emit("audio", pcm)
                elif isinstance(event, program.TextDelta):
                    emit("text", event.text)
                else:
                    finished = event.reason
            if finished:
                reason = finished
                break
            rows = torch.stack(list(plan.pending))
            plan.pending.clear()
            room -= len(rows)
            if room < 0:
                break
            hidden = self.lm.extend(state, rows)
        if stream is not None and (pcm := stream.finish()):
            emit("audio", pcm)
        made = plan.sampled_rows
        return {"finish_reason": reason,
                "usage": {"prompt_tokens": length, "completion_tokens": made, "total_tokens": length + made}}
