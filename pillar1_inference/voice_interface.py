"""
StoicLM — Voice Interface (Jarvis Mode)
========================================
Provides local Speech-to-Text (STT) and Text-to-Speech (TTS) capabilities.

Dependencies:
    pip install openai-whisper pyttsx3 SoundFile sounddevice
"""

import os
import io
import wave
try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

try:
    import whisper
except ImportError:
    whisper = None

class VoiceInterface:
    def __init__(self):
        self._stt_model = None
        self._tts_engine = None

    def _init_whisper(self):
        if whisper is None:
            raise ImportError("Whisper is not installed. Run: uv pip install openai-whisper")
        if self._stt_model is None:
            print("[Voice] Loading Whisper STT model (base)...")
            self._stt_model = whisper.load_model("base")

    def _init_tts(self):
        if pyttsx3 is None:
            raise ImportError("pyttsx3 is not installed. Run: uv pip install pyttsx3")
        if self._tts_engine is None:
            print("[Voice] Initializing pyttsx3 TTS engine...")
            self._tts_engine = pyttsx3.init()
            # Try to select a good voice
            voices = self._tts_engine.getProperty('voices')
            for voice in voices:
                if "Zira" in voice.name or "Hazel" in voice.name or "female" in voice.name.lower():
                    self._tts_engine.setProperty('voice', voice.id)
                    break
            self._tts_engine.setProperty('rate', 170)  # slightly faster

    def transcribe_audio(self, audio_file_path: str) -> str:
        """Transcribe an audio file to text using Whisper."""
        self._init_whisper()
        result = self._stt_model.transcribe(audio_file_path)
        return result["text"].strip()

    def speak(self, text: str):
        """Speak text aloud using the local TTS engine."""
        self._init_tts()
        print(f"[Voice] Speaking: {text}")
        self._tts_engine.say(text)
        self._tts_engine.runAndWait()

# Singleton instance
voice = VoiceInterface()
