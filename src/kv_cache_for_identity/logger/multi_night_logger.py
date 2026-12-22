import json
from dataclasses import asdict
from pathlib import Path
from typing import Any


class MultiNightLogger:
    def __init__(self, path: Path, conditions: Any):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(asdict(conditions), ensure_ascii=False) + "\n")

    def log(self, event: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
        if event["type"] == "generation":
            print(f"{event['mode']} seed={event['seed']} {event['phase']} "
                  f"night={event['night']} step={event['step']} "
                  f"context={event['context_token_count']} tokens", flush=True)


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)
