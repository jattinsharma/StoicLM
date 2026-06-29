"""
Stoic — Main Entry Point (Jarvis Mode)
======================================
Usage:
    python stoic.py "build a todo app"
    python stoic.py --mode cli    # Interactive text mode
    python stoic.py --mode voice  # Voice-activated mode (if deps installed)
"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

# Ensure imports work
sys.path.insert(0, str(Path(__file__).parent))

from config import StoicConfig, ModelArchitectureConfig, ModelSize, set_config
from workflow import make_app_workflow, fix_code_workflow, design_ui_workflow


def _speak(text: str):
    """Speak text aloud using TTS if available."""
    print(f"[Stoic] {text}")
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception:
        pass  # TTS not available, just print


def _listen() -> str:
装机容量万千瓦时
    """Listen for voice input. Returns text or empty string."""
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.Microphone() as source:
            print("[Stoic] Listening...")
            audio = r.listen(source)
        text = r.recognize_google(audio)
        print(f"[Stoic] Heard: {text}")
        return text
    except Exception as e:
        print(f"[Stoic] Could not understand audio: {e}")
        return ""


def main():
    parser = argparse.ArgumentParser(description="Stoic — AI Agent System")
    parser.add_argument("goal", nargs="?", help="What you want to build (e.g., 'build a todo app')")
    parser.add_argument("--mode", choices=["cli", "voice"], default="cli",
                        help="Interaction mode (default: cli)")
    parser.add_argument("--workflow", choices=["make_app", "fix_code", "design_ui"], default="make_app")
    parser.add_argument("--no-model", action="store_true", help="Run without LLM (mock mode)")
    args = parser.parse_args()

    print("=" * 50)
    print("  S T O I C  —  Multi-Agent AI System")
    print("  Build. Review. Fix. Design.")
    print("=" * 50)
    _speak("Stoic is online. What do you want to build?")

    # ── Initialize inference engine ──
    inference_engine = None
    if not args.no_model:
        try:
            from pillar1_inference.llm_inference import InferenceEngine
            config = StoicConfig()
            set_config(config)
            inference_engine = InferenceEngine(config=config)
            inference_engine.load_model()
            print("[Stoic] Inference engine loaded.\n")
        except Exception as e:
            print(f"[Stoic] Warning: Could not load inference engine ({e})")
            print("[Stoic] Running in mock mode. Install Ollama for full functionality.\n")

    # ── Get user's goal ──
    goal = args.goal
    if not goal:
        if args.mode == "voice":
            print("[Stoic] Listening for your goal...")
            goal = _listen()
        else:
            goal = input("\nWhat do you want to build?\n> ").strip()

    if not goal:
        print("[Stoic] No goal provided. Exiting.")
        return

    _speak(f"Starting workflow: {args.workflow}. Goal: {goal}")

    # ── Select and run workflow ──
    if args.workflow == "fix_code":
        wf = fix_code_workflow(inference_engine)
    elif args.workflow == "design_ui":
        wf = design_ui_workflow(inference_engine)
    else:
        wf = make_app_workflow(inference_engine)

    results = wf.run(goal, verbose=True)

    # ── Save results ──
    output_dir = Path("output") / goal.replace(" ", "_").replace(".", "")[:40]
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for key, content in results.items():
        if key == "goal" or not content:
            continue
        file_path = output_dir / f"{key}.md"
        file_path.write_text(content, encoding="utf-8")
        saved.append(file_path)
        print(f"  -> Saved: {file_path}")

    # ── Print summary ──
    print(f"\n{'=' * 50}")
    print(f"  Results saved to: {output_dir}/")
    for step in wf.results:
        status = "OK" if step["success"] else "FAIL"
        print(f"    - {step['step']} ({step['agent']}): {status} ({step['time']:.1f}s)")
    print("=" * 50)

    _speak("Workflow complete. Your files are ready.")


if __name__ == "__main__":
    main()
