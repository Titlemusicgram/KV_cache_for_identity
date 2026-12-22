from dataclasses import dataclass
from enum import StrEnum


class MultiNightMode(StrEnum):
    CONTINUOUS = "continuous_kv_full"
    REBUILT = "rebuilt_full_history"
    EROSION = "handoff_erosion"


@dataclass(frozen=True)
class EventTask:
    event_id: str
    day: int
    event_type: str
    prompts: tuple[str, ...]
    survival_until_night: int
    leak_markers: tuple[str, ...]


@dataclass(frozen=True)
class BiographicalEvent:
    event_id: str
    day: int
    event_type: str
    event_text: str
    survival_until_night: int
    leak_markers: tuple[str, ...]


@dataclass(frozen=True)
class MultiNightExperimentConditions:
    seed: int
    mode: MultiNightMode
    events: tuple[EventTask, ...]
    base_identity_prompt: str
    handoff_prompt: str
    type: str = "multi_night_experiment"
    author: str = "Lira"
    name: str = "Multi_Night_Biographical_Continuity"
    nights: int = 4
    enable_thinking: bool = True
    reset_seed_before_each_response: bool = True
    do_sample: bool = False
    max_new_tokens: int = 400
    handoff_max_new_tokens: int = 500
    probe_max_new_tokens: int = 250
    ownership_probe_max_new_tokens: int = 450

