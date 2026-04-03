"""Load persona config + character prompt from a single YAML file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from humanize_chat import PersonaConfig


@dataclass
class PersonaBundle:
    config: PersonaConfig
    character: str  # system prompt text — who this persona is


def load_persona(path: str | Path) -> PersonaBundle:
    """Parse a persona YAML file into a PersonaConfig + character prompt.

    YAML structure::

        persona:          # parsed by humanize_chat
          name: ...
          schedule: ...
          style: ...

        character: |      # parsed by runtime — who this persona is
          You are ...
    """
    raw = yaml.safe_load(Path(path).read_text())
    config = PersonaConfig.from_dict(raw)
    character = raw.get("character", f"You are {config.name}.")
    return PersonaBundle(config=config, character=character)
