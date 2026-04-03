import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from persona_bot.bot import run

if __name__ == "__main__":
    # Usage: python main.py [personas/business.yaml]
    persona = sys.argv[1] if len(sys.argv) > 1 else None
    run(persona)
