"""Sanad CLI — talk to Sanad via text or voice.

Usage
-----
  python sanad_cli.py                     # text mode (type commands)
  python sanad_cli.py --voice             # voice mode (speak commands)
  python sanad_cli.py --voice --lang ar   # voice mode in Arabic

Text mode examples:
  > check for cylinders
  > scan the feed
  > status
  > quit
"""

from __future__ import annotations

import argparse
import sys

from sanad.agent import SanadAgent


def main():
    parser = argparse.ArgumentParser(description="Sanad — HawkSight AI Companion")
    parser.add_argument("--voice", action="store_true",
                        help="Use voice input/output instead of text")
    parser.add_argument("--lang", default="en",
                        choices=["en", "ar"],
                        help="Language: en (English) or ar (Arabic)")
    parser.add_argument("--model", default=None,
                        help="Path to YOLO model weights")
    parser.add_argument("--demo", action="store_true",
                        help="Run with simulated detections (no YOLO needed)")
    args = parser.parse_args()

    language = "ar-AE" if args.lang == "ar" else "en-US"

    print("=" * 50)
    print("  Sanad (سند) — HawkSight AI Companion")
    print("=" * 50)
    print()

    agent = SanadAgent(
        model_path=args.model,
        voice=args.voice,
        language=language,
        demo=args.demo,
    )
    agent.setup()

    if args.voice:
        agent.run_voice_loop()
    else:
        # Text mode
        print("\nType a command (or 'quit' to exit):\n")
        while True:
            try:
                text = input("[You]: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text.lower() in ("quit", "exit", "q", "خروج"):
                break
            response = agent.process(text)
            print(f"[Sanad]: {response}\n")

    print("\nSanad signing off. Stay safe. 🛡️")


if __name__ == "__main__":
    main()
