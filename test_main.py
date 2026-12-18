import io
import math
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

import main


def _write_test_wav(path: Path, duration_s: float = 1.5, freq_hz: float = 220.0) -> None:
    sr = main.SAMPLE_RATE
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    envelope = np.where((t > 0.55) & (t < 0.80), 0.0, 0.35 + 0.15 * np.sin(2 * np.pi * 2.0 * t))
    samples = (envelope * np.sin(2 * np.pi * freq_hz * t) * 32767.0).astype("<i2")

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _make_wav_bytes(duration_s: float = 1.5) -> bytes:
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "in.wav"
        _write_test_wav(wav_path, duration_s=duration_s)
        buf.write(wav_path.read_bytes())
    return buf.getvalue()


def _fake_vosk_result(text: str = "the three cats sat") -> dict:
    return {
        "engine": "vosk",
        "model": main.VOSK_MODEL_NAME,
        "text": text,
        "words": [
            {"word": word, "start": i * 0.2, "end": (i + 1) * 0.2, "confidence": 0.92}
            for i, word in enumerate(text.split())
        ],
        "constrained_vocabulary": False,
    }


class TextAndScoringTests(unittest.TestCase):
    def test_normalize_text_matches_digits_and_words(self) -> None:
        self.assertEqual(
            main.normalize_text("I see 3 cats and 21 dogs."),
            main.normalize_text("I see three cats and twenty-one dogs!"),
        )

    def test_align_words_handles_whisper_punctuation_and_digits(self) -> None:
        aligned = main.align_words("I have three red apples.", "I have 3 red apples!")
        self.assertEqual(aligned["correct"], 5)
        self.assertEqual(aligned["substitutions"], 0)
        self.assertEqual(aligned["accuracy_score"], 100.0)

    def test_align_words_counts_errors(self) -> None:
        aligned = main.align_words("the cat sat on the mat", "the bat sat on mat")
        self.assertEqual(aligned["correct"], 4)
        self.assertEqual(aligned["substitutions"], 1)
        self.assertEqual(aligned["deletions"], 1)
        self.assertEqual(aligned["insertions"], 0)

    def test_proficiency_waits_for_comprehension(self) -> None:
        prof = main.calculate_reading_proficiency(90.0, 85.0, 80.0, None)
        self.assertEqual(prof["status"], "waiting_for_comprehension")
        self.assertEqual(prof["weakest_skill"], "prosody")
        self.assertIsNone(prof["overall_score"])

    def test_proficiency_applies_accuracy_gate(self) -> None:
        prof = main.calculate_reading_proficiency(50.0, 100.0, 100.0, 100.0)
        self.assertEqual(prof["status"], "complete")
        self.assertEqual(prof["overall_score"], 59.0)
        self.assertIn("accuracy_below_60", prof["gates_applied"])


class PreloadAndGroqParsingTests(unittest.TestCase):
    def test_auto_preload_stays_lazy_when_groq_key_present(self) -> None:
        with patch.dict(
            os.environ,
            {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": "gsk_live", "PRELOAD_MODEL": "auto"},
            clear=False,
        ):
            self.assertFalse(main._should_preload_vosk())

    def test_auto_preload_loads_vosk_when_groq_key_missing_or_vosk_mode(self) -> None:
        with patch.dict(
            os.environ,
            {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": "", "PRELOAD_MODEL": "auto"},
            clear=False,
        ):
            self.assertTrue(main._should_preload_vosk())

        with patch.dict(
            os.environ,
            {"ASR_ENGINE": "vosk", "GROQ_API_KEY": "gsk_live", "PRELOAD_MODEL": "auto"},
            clear=False,
        ):
            self.assertTrue(main._should_preload_vosk())

    def test_parse_groq_verbose_maps_confidence_and_filters_hallucination(self) -> None:
        payload = {
            "text": "The cat sat. Thank you for watching.",
            "words": [
                {"word": "The", "start": 0.1, "end": 0.25},
                {"word": "cat", "start": 0.3, "end": 0.55},
                {"word": "sat.", "start": 0.6, "end": 0.9},
                {"word": "Thank", "start": 2.0, "end": 2.2},
                {"word": "you", "start": 2.25, "end": 2.4},
                {"word": "for", "start": 2.45, "end": 2.6},
                {"word": "watching.", "start": 2.65, "end": 3.0},
            ],
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "The cat sat.",
                    "avg_logprob": -0.15,
                    "no_speech_prob": 0.02,
                    "compression_ratio": 1.0,
                },
                {
                    "start": 1.9,
                    "end": 3.1,
                    "text": "Thank you for watching.",
                    "avg_logprob": -1.35,
                    "no_speech_prob": 0.95,
                    "compression_ratio": 1.1,
                },
            ],
        }

        parsed = main._parse_groq_verbose_response(payload, constrained_vocabulary=False)
        self.assertEqual(parsed["text"], "The cat sat.")
        self.assertEqual(len(parsed["words"]), 3)
        self.assertEqual(parsed["filtered_hallucinated_segments"], 1)
        self.assertEqual(parsed["words"][0]["confidence"], round(math.exp(-0.15), 4))

    def test_transcribe_groq_sends_valid_multipart_body(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = request.read()
            return httpx.Response(
                200,
                json={"text": "hello", "words": [{"word": "hello", "start": 0.0, "end": 0.4}], "segments": []},
            )

        mock_client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                wav_path = Path(tmp) / "sample.wav"
                _write_test_wav(wav_path)
                with (
                    patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_key"}, clear=False),
                    patch("main.get_http_client", return_value=mock_client),
                ):
                    result = main.transcribe_groq(wav_path, reference_text="hello", constrain_vocabulary=False)
        finally:
            mock_client.close()

        self.assertEqual(result["text"], "hello")
        self.assertEqual(captured["auth"], "Bearer gsk_test_key")
        body = captured["body"]
        assert isinstance(body, bytes)
        self.assertEqual(body.count(b'name="timestamp_granularities[]"'), 2)
        self.assertIn(b"\r\n\r\nword\r\n", body)
        self.assertIn(b"\r\n\r\nsegment\r\n", body)
        self.assertNotIn(b'name="prompt"', body)


class HybridRoutingTests(unittest.TestCase):
    def test_hybrid_uses_groq_when_healthy_without_calling_vosk(self) -> None:
        fake_groq = {
            "engine": "groq",
            "model": main.GROQ_MODEL,
            "text": "the cat sat",
            "words": [],
            "constrained_vocabulary": False,
        }
        with (
            patch.dict(os.environ, {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": "gsk_ok"}, clear=False),
            patch("main.transcribe_groq", return_value=fake_groq) as mock_groq,
            patch("main.transcribe_vosk") as mock_vosk,
        ):
            res = main.transcribe_audio("dummy.wav", b"\x00\x00", reference_text="the cat sat")

        mock_groq.assert_called_once()
        mock_vosk.assert_not_called()
        self.assertEqual(res["engine"], "groq")
        self.assertFalse(res["fallback_used"])
        self.assertIsNone(res["fallback_reason"])

    def test_hybrid_falls_back_to_vosk_on_groq_429(self) -> None:
        with (
            patch.dict(os.environ, {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": "gsk_ok"}, clear=False),
            patch(
                "main.transcribe_groq",
                side_effect=main.GroqRateLimitError("Groq API rate limit reached: Retry after 10s."),
            ),
            patch("main.transcribe_vosk", return_value=_fake_vosk_result("the cat sat")) as mock_vosk,
        ):
            res = main.transcribe_audio("dummy.wav", b"\x00\x00", reference_text="the cat sat")

        mock_vosk.assert_called_once()
        self.assertEqual(res["engine"], "vosk")
        self.assertEqual(res["model"], main.VOSK_MODEL_NAME)
        self.assertTrue(res["fallback_used"])
        self.assertIn("rate limit", res["fallback_reason"].lower())

    def test_hybrid_falls_back_to_vosk_when_groq_key_missing(self) -> None:
        with (
            patch.dict(os.environ, {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": ""}, clear=False),
            patch("main.transcribe_groq") as mock_groq,
            patch("main.transcribe_vosk", return_value=_fake_vosk_result("the cat sat")) as mock_vosk,
        ):
            res = main.transcribe_audio("dummy.wav", b"\x00\x00")

        mock_groq.assert_not_called()
        mock_vosk.assert_called_once()
        self.assertEqual(res["engine"], "vosk")
        self.assertTrue(res["fallback_used"])
        self.assertIn("GROQ_API_KEY", res["fallback_reason"])

    def test_hybrid_falls_back_when_groq_returns_empty_transcript(self) -> None:
        empty_groq = {
            "engine": "groq",
            "model": main.GROQ_MODEL,
            "text": "",
            "words": [],
            "constrained_vocabulary": False,
        }
        with (
            patch.dict(os.environ, {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": "gsk_ok"}, clear=False),
            patch("main.transcribe_groq", return_value=empty_groq),
            patch("main.transcribe_vosk", return_value=_fake_vosk_result("cat")),
        ):
            res = main.transcribe_audio("dummy.wav", b"\x00\x00")

        self.assertEqual(res["engine"], "vosk")
        self.assertEqual(res["text"], "cat")
        self.assertTrue(res["fallback_used"])

    def test_vosk_mode_skips_groq_completely(self) -> None:
        with (
            patch.dict(os.environ, {"ASR_ENGINE": "vosk", "GROQ_API_KEY": "gsk_ok"}, clear=False),
            patch("main.transcribe_groq") as mock_groq,
            patch("main.transcribe_vosk", return_value=_fake_vosk_result("cat")) as mock_vosk,
        ):
            res = main.transcribe_audio("dummy.wav", b"\x00\x00")

        mock_groq.assert_not_called()
        mock_vosk.assert_called_once()
        self.assertEqual(res["engine"], "vosk")
        self.assertFalse(res["fallback_used"])


class RouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(main.app)

    def test_root_and_health_report_hybrid_status(self) -> None:
        with patch.dict(
            os.environ,
            {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": "gsk_dummy"},
            clear=False,
        ):
            root_res = self.client.get("/")
            health_res = self.client.get("/health")

        self.assertEqual(root_res.status_code, 200)
        self.assertEqual(root_res.json()["engine"], "hybrid")
        self.assertEqual(root_res.json()["fallback_engine"], "vosk")

        self.assertEqual(health_res.status_code, 200)
        health_data = health_res.json()
        self.assertEqual(health_data["engine_mode"], "hybrid")
        self.assertTrue(health_data["groq_api_key_configured"])
        self.assertIn("model_path_exists", health_data)
        self.assertIn("model_loaded", health_data)

    def test_analyze_end_to_end_uses_groq_and_falls_back_to_vosk(self) -> None:
        wav_bytes = _make_wav_bytes(duration_s=1.5)

        def fake_convert(src: Path, dst: Path) -> None:
            Path(dst).write_bytes(Path(src).read_bytes())

        # 1. Groq primary succeeds
        groq_ok_client = httpx.Client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(
                    200,
                    json={
                        "text": "The 3 cats sat.",
                        "words": [
                            {"word": "The", "start": 0.1, "end": 0.25},
                            {"word": "3", "start": 0.3, "end": 0.5},
                            {"word": "cats", "start": 0.55, "end": 0.85},
                            {"word": "sat.", "start": 0.9, "end": 1.2},
                        ],
                        "segments": [
                            {"start": 0.0, "end": 1.3, "text": "The 3 cats sat.", "avg_logprob": -0.1, "no_speech_prob": 0.01}
                        ],
                    },
                )
            )
        )
        try:
            with (
                patch.dict(os.environ, {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": "gsk_dummy"}, clear=False),
                patch("main.convert_to_wav", side_effect=fake_convert),
                patch("main.get_http_client", return_value=groq_ok_client),
            ):
                res_groq = self.client.post(
                    "/analyze",
                    files={"file": ("sample.wav", wav_bytes, "audio/wav")},
                    data={"reference_text": "The three cats sat.", "comprehension_score": "90"},
                )
        finally:
            groq_ok_client.close()

        self.assertEqual(res_groq.status_code, 200)
        payload_groq = res_groq.json()
        self.assertEqual(payload_groq["engine"], "groq")
        self.assertEqual(payload_groq["accuracy"]["accuracy_score"], 100.0)
        self.assertFalse(payload_groq["notes"]["fallback_used"])

        # 2. Groq fails with 503 -> automatic Vosk fallback still returns HTTP 200
        groq_fail_client = httpx.Client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(503, json={"error": {"message": "Service unavailable"}})
            )
        )
        try:
            with (
                patch.dict(os.environ, {"ASR_ENGINE": "hybrid", "GROQ_API_KEY": "gsk_dummy"}, clear=False),
                patch("main.convert_to_wav", side_effect=fake_convert),
                patch("main.get_http_client", return_value=groq_fail_client),
                patch("main.transcribe_vosk", return_value=_fake_vosk_result("the three cats sat")),
            ):
                res_fallback = self.client.post(
                    "/analyze",
                    files={"file": ("sample.wav", wav_bytes, "audio/wav")},
                    data={"reference_text": "The three cats sat.", "comprehension_score": "90"},
                )
        finally:
            groq_fail_client.close()

        self.assertEqual(res_fallback.status_code, 200)
        payload_fb = res_fallback.json()
        self.assertEqual(payload_fb["engine"], "vosk")
        self.assertEqual(payload_fb["model"], main.VOSK_MODEL_NAME)
        self.assertEqual(payload_fb["accuracy"]["accuracy_score"], 100.0)
        self.assertTrue(payload_fb["notes"]["fallback_used"])
        self.assertIn("503", payload_fb["notes"]["fallback_reason"])

    def test_groq_only_mode_returns_429_when_rate_limited(self) -> None:
        wav_bytes = _make_wav_bytes(duration_s=1.0)

        def fake_convert(src: Path, dst: Path) -> None:
            Path(dst).write_bytes(Path(src).read_bytes())

        groq_429_client = httpx.Client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(429, json={"error": {"message": "Too many requests"}})
            )
        )
        try:
            with (
                patch.dict(os.environ, {"ASR_ENGINE": "groq", "GROQ_API_KEY": "gsk_dummy"}, clear=False),
                patch("main.convert_to_wav", side_effect=fake_convert),
                patch("main.get_http_client", return_value=groq_429_client),
            ):
                res = self.client.post(
                    "/analyze",
                    files={"file": ("sample.wav", wav_bytes, "audio/wav")},
                    data={"reference_text": "cat"},
                )
        finally:
            groq_429_client.close()

        self.assertEqual(res.status_code, 429)


if __name__ == "__main__":
    unittest.main()
