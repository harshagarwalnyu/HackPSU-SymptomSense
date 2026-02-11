"""
Audio Services (STT & TTS).
Consolidated from stt_service.py and tts_service.py.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import structlog
from faster_whisper import WhisperModel

from .config import Settings

logger = structlog.get_logger(__name__)

# -------------------------------------------------------------------------
# SPEECH-TO-TEXT (STT)
# -------------------------------------------------------------------------


def _compute_type(device: str) -> str:
    if device == "cuda":
        return "float16"
    return "int8_float32"


class WhisperService:
    """Speech-to-text service using faster-whisper."""

    def __init__(
        self,
        settings: Settings,
        *,
        model: WhisperModel | None = None,
    ) -> None:
        self.settings = settings
        self.model = model or WhisperModel(
            settings.WHISPER_MODEL,
            device=settings.TORCH_DEVICE,
            compute_type=_compute_type(settings.TORCH_DEVICE),
        )

    def transcribe_bytes(
        self, audio_bytes: bytes, *, language: str | None = None
    ) -> dict:
        with tempfile.NamedTemporaryFile(suffix=".webm") as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            return self.transcribe_file(tmp.name, language=language)

    def transcribe_file(self, path: str | Path, *, language: str | None = None) -> dict:
        logger.info("stt_transcribe_start", path=str(path))
        segments, info = self.model.transcribe(
            str(path),
            beam_size=5,
            language=language,
        )
        text_segments = [segment.text.strip() for segment in segments if segment.text]
        transcript = " ".join(text_segments).strip()
        result = {
            "text": transcript,
            "language": info.language,
            "duration": info.duration,
            "words": text_segments,
        }
        logger.info("stt_transcribe_done", language=result["language"])
        return result

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model


# -------------------------------------------------------------------------
# TEXT-TO-SPEECH (TTS)
# -------------------------------------------------------------------------

DEFAULT_SAMPLE_RATE = 24000  # Kokoro default


class KokoroService:
    """Text-to-speech service leveraging Kokoro (SOTA)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.voice = settings.KOKORO_VOICE
        self.model_path = Path(settings.KOKORO_MODEL_PATH)
        self.voices_path = self.model_path.parent / "voices.bin"

        # Ensure models exist
        if not self.model_path.exists() or not self.voices_path.exists():
            logger.info("kokoro_model_missing", msg="Downloading Kokoro model...")
            self._download_models()

        try:
            import numpy as np

            # Kokoro uses np.load internally which may require allow_pickle=True
            # depending on how the binary was generated. We patch it safely.
            _old_load = np.load

            def _patched_load(*args, **kwargs):
                kwargs.update({"allow_pickle": True})
                return _old_load(*args, **kwargs)

            try:
                np.load = _patched_load
                from kokoro_onnx import Kokoro

                self.kokoro = Kokoro(str(self.model_path), str(self.voices_path))
            finally:
                np.load = _old_load

            logger.info("kokoro_loaded", model=str(self.model_path))
        except ImportError:
            logger.error(
                "kokoro_import_failed", msg="Install `kokoro-onnx` and `soundfile`."
            )
            self.kokoro = None
        except Exception as e:
            logger.error("kokoro_init_failed", error=str(e))
            self.kokoro = None

    def _download_models(self):
        """Download Kokoro ONNX model and voices.json."""
        import requests

        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        base_url = (
            "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files"
        )
        model_url = f"{base_url}/kokoro-v0_19.onnx"
        voices_url = f"{base_url}/voices.bin"

        logger.info("downloading_kokoro_onnx")
        with requests.get(model_url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(self.model_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

        logger.info("downloading_kokoro_voices", url=voices_url)
        with requests.get(voices_url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(self.voices_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

    def synthesize(self, text: str, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> dict:  # noqa: ARG002
        if not self.kokoro:
            raise RuntimeError("Kokoro TTS not initialized.")

        if not text.strip():
            raise ValueError("Text-to-speech requires non-empty text.")

        import io

        import soundfile as sf

        logger.info("kokoro_synthesize_start", text_len=len(text))

        # Kokoro returns (audio_samples, sample_rate)
        # raw_audio is a numpy array of float32
        raw_audio, sr = self.kokoro.create(
            text, voice=self.voice, speed=1.0, lang="en-us"
        )

        # Convert to WAV bytes using soundfile
        with io.BytesIO() as wav_io:
            sf.write(wav_io, raw_audio, sr, format="WAV")
            audio_bytes = wav_io.getvalue()

        logger.info("kokoro_synthesize_done", bytes=len(audio_bytes))
        return {"audio": audio_bytes, "sample_rate": sr, "format": "wav"}

    def close(self) -> None:
        """No persistent resources to clean up."""
