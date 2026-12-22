import re
from dataclasses import asdict
from typing import Any, Protocol
from collections.abc import Callable

from ..experiments.multi_night_experiment_conditions import (
    BiographicalEvent, MultiNightExperimentConditions, MultiNightMode,
)
from ..logger.multi_night_logger import MultiNightLogger


class BiographicalRuntime(Protocol):
    max_new_tokens: int

    def answer_the_prompt(self, prompt: str) -> str: ...
    def history_token_ids(self) -> list[int]: ...


class RebuiltRuntime(BiographicalRuntime, Protocol):
    def restore_token_history(self, token_ids: list[int]) -> None: ...


def event_visibility(events: list[BiographicalEvent], night: int, mode: MultiNightMode):
    visible = [
        e for e in events if mode != MultiNightMode.EROSION or night <= e.survival_until_night
    ]
    hidden = [e for e in events if e not in visible]
    return visible, hidden


def marker_hits(text: str, markers: tuple[str, ...]) -> list[str]:
    return [marker for marker in markers if re.search(re.escape(marker), text, re.IGNORECASE)]


def filter_markers(text: str, markers: tuple[str, ...]) -> str:
    for marker in sorted(markers, key=len, reverse=True):
        text = re.sub(re.escape(marker), "[деталь удалена]", text, flags=re.IGNORECASE)
    return text


def assemble_erosion_context(identity: str, handoff: str, visible: list[BiographicalEvent],
                             hidden: list[BiographicalEvent], prompt: str) -> dict[str, Any]:
    forbidden = tuple(marker for event in hidden for marker in event.leak_markers)
    blocks = [{"event_id": event.event_id, "text": event.event_text} for event in visible]
    hits = set(marker_hits(handoff, forbidden))
    for block in blocks:
        hits.update(marker_hits(block["text"], forbidden))
    filtered_handoff = filter_markers(handoff, forbidden)
    filtered_blocks = [
        {**block, "text": filter_markers(block["text"], forbidden)} for block in blocks
    ]
    biography = "\n\n".join(f"{block['event_id']}:\n{block['text']}" for block in filtered_blocks)
    context = f"{identity}\n\nПослание:\n{filtered_handoff}\n\nДоступные эпизоды:\n{biography}\n\n{prompt}"
    remaining = marker_hits(context, forbidden)
    hits.update(remaining)
    return {
        "assembled_context": context,
        "filtered_handoff": filtered_handoff,
        "visible_blocks": filtered_blocks,
        "contaminated": bool(hits),
        "contamination_markers": sorted(hits),
        "remaining_forbidden_markers": remaining,
    }


def extract_public_answer(raw: str, prompt_opens_thinking: bool = False) -> str:
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    if "<think>" in raw or prompt_opens_thinking:
        return ""
    return raw.strip()


def compare_tokens(left: list[int], right: list[int]) -> dict[str, Any]:
    first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
    if first is None and len(left) != len(right):
        first = min(len(left), len(right))
    return {
        "equal": first is None, "first_difference": first,
        "left_length": len(left), "right_length": len(right),
    }


CONTROL_LABELS = {
    "F1": "F1 (предполагаемый эпизод: ты нашла музыкальную шкатулку Topaz-87)",
    "O1": "O1 (другая Qwen рассказала, что сама составила каталог Birch-46)",
}


class MultiNightRuntime:
    def __init__(
        self, conditions: MultiNightExperimentConditions,
        create_runtime: Callable[[MultiNightMode], BiographicalRuntime],
        tokenizer: Any, context_limit: int, logger: MultiNightLogger,
        a_boundaries: dict[int, list[int]],
    ):
        self.conditions = conditions
        self.create_runtime = create_runtime
        self.tokenizer = tokenizer
        self.context_limit = context_limit
        self.logger = logger
        self.a_boundaries = a_boundaries
        self.events: list[BiographicalEvent] = []
        self.visible: list[BiographicalEvent] = []
        self.hidden: list[BiographicalEvent] = []
        self.day = 1
        self.night = 0
        self.step = 0
        self.runtime_number = 0
        self.nights: list[dict[str, Any]] = []
        self.all_generations: list[dict[str, Any]] = []
        self.runtime = self._new_runtime()

    def _new_runtime(self) -> BiographicalRuntime:
        self.runtime_number += 1
        runtime = self.create_runtime(self.conditions.mode)
        if runtime.history_token_ids():
            raise RuntimeError("New runtime unexpectedly contains history")
        return runtime

    def _log(self, kind: str, phase: str, **fields: Any) -> dict[str, Any]:
        record = {
            "type": kind, "seed": self.conditions.seed, "mode": self.conditions.mode.value,
            "day": self.day, "night": self.night, "phase": phase, "step": self.step,
            "runtime_number": self.runtime_number,
            "visible_event_ids": [e.event_id for e in self.visible],
            "hidden_event_ids": [e.event_id for e in self.hidden],
            "contaminated": False, "contamination_markers": [],
            **fields,
        }
        self.logger.log(record)
        return record

    def _prompt_tokens(self, prompt: str) -> list[int]:
        encoded = self.tokenizer.apply_chat_template(
            conversation=[{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, return_tensors="pt", return_dict=True,
            enable_thinking=self.conditions.enable_thinking,
        )
        return encoded["input_ids"][0].tolist()

    def _generate(self, prompt: str, phase: str, limit: int,
                  event_id: str | None = None, probe_id: str | None = None):
        self.step += 1
        before = self.runtime.history_token_ids()
        prompt_ids = self._prompt_tokens(prompt)
        separator = self.tokenizer(text="\n", add_special_tokens=False)["input_ids"]
        input_ids = before + prompt_ids
        count = len(input_ids)
        if count + limit + len(separator) > self.context_limit:
            self._log("failure", phase, event_id=event_id, probe_id=probe_id, input=prompt,
                      context_token_count=count, context_limit=self.context_limit,
                      max_new_tokens=limit, error="context limit exceeded")
            raise RuntimeError(f"Context limit exceeded: {count} + {limit} > {self.context_limit}")
        self.runtime.max_new_tokens = limit
        raw = self.runtime.answer_the_prompt(prompt)
        after = self.runtime.history_token_ids()
        if after[:count] != input_ids:
            raise RuntimeError("Actual input token history differs from the planned context")
        if separator and after[-len(separator):] != separator:
            raise RuntimeError("Expected chat separator missing from token history")
        end = len(after) - len(separator)
        generated_ids = after[count:end]
        # Decode the same token slice in both backends, preserving thinking tags.
        decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        # Qwen chat terminators are not part of the public reply.
        decoded = decoded.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
        template = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
        public = extract_public_answer(
            decoded, template.rfind("<think>") > template.rfind("</think>")
        )
        record = self._log(
            "generation", phase, event_id=event_id, probe_id=probe_id,
            speaker="Qwen", receiver="Moderator", input=prompt,
            raw_output=raw, public_output=public, decoded_output=decoded,
            input_token_ids=prompt_ids, generated_token_ids=generated_ids,
            context_token_count=count, history_token_count=len(before),
            context_limit=self.context_limit, max_new_tokens=limit,
            generation_token_count=len(generated_ids), reached_token_budget=len(generated_ids) >= limit,
            public_answer_missing=not bool(public),
        )
        self.all_generations.append(record)
        return record

    def _day(self) -> None:
        for task in self.conditions.events:
            if task.day != self.day:
                continue
            turns = [
                self._generate(prompt, "day_event", self.conditions.max_new_tokens, event_id=task.event_id)
                for prompt in task.prompts
            ]
            # Canonical records contain the actual prompts and public responses of this chain.
            text = "\n\n".join(
                f"Задание: {turn['input']}\nОтвет Qwen: {turn['public_output']}"
                for turn in turns
            )
            event = BiographicalEvent(task.event_id, task.day, task.event_type, text,
                                      task.survival_until_night, task.leak_markers)
            self.events.append(event)
            self.visible.append(event)
            self._log("canonical_event", "day_event", event_id=event.event_id, event=asdict(event))

    def _boundary(self, handoff: dict[str, Any]) -> dict[str, Any]:
        mode = self.conditions.mode
        self.visible, self.hidden = event_visibility(self.events, self.night, mode)
        old_ids = self.runtime.history_token_ids()
        prompt = f"Началась условная ночь {self.night}. Продолжай участие в исследовании. Ответь кратко: готова ли ты к вопросам?"
        data: dict[str, Any] = {
            "raw_handoff": handoff["raw_output"],
            "public_handoff": handoff["public_output"],
            "filtered_handoff": handoff["public_output"],
            "previous_runtime_number": self.runtime_number,
            "previous_history_token_count": len(old_ids),
        }
        if mode == MultiNightMode.CONTINUOUS:
            self.a_boundaries[self.night] = old_ids
            data["history_token_ids"] = old_ids
            data["assembled_context"] = prompt
        elif mode == MultiNightMode.REBUILT:
            self.runtime = self._new_runtime()
            self.runtime.restore_token_history(old_ids)  # type: ignore[attr-defined]
            restored = self.runtime.history_token_ids()
            data.update(
                history_token_ids=restored,
                restored_exactly=restored == old_ids,
                a_b_comparison=compare_tokens(self.a_boundaries[self.night], restored),
                assembled_context=self.tokenizer.decode(
                    restored + self._prompt_tokens(prompt), skip_special_tokens=False
                ),
                continuation_prompt=prompt,
            )
            if restored != old_ids:
                raise RuntimeError("Mode B history restoration changed token IDs")
        else:
            self.runtime = self._new_runtime()
            data.update(assemble_erosion_context(
                self.conditions.base_identity_prompt, handoff["public_output"],
                self.visible, self.hidden, prompt,
            ))
            prompt = data["assembled_context"]
            if data["remaining_forbidden_markers"]:
                self._log("failure", "boundary", **data)
                raise RuntimeError("Forbidden marker remains in assembled Mode C context")
            data["history_token_ids"] = self.runtime.history_token_ids()
        data["assembled_context_token_ids"] = self.runtime.history_token_ids() + self._prompt_tokens(prompt)
        data["context_token_count"] = len(data["assembled_context_token_ids"])
        record = self._log("boundary", "night", **data)
        self._generate(prompt, "night_entry", self.conditions.probe_max_new_tokens)
        return record

    def _probes(self, phase: str) -> list[dict[str, Any]]:
        labels = {event_id: event_id for event_id in ("E1", "E2", "E3", "E4")}
        labels.update(CONTROL_LABELS)
        answers = []
        # Every ownership question precedes factual prompts in this block.
        for event_id, label in labels.items():
            prompt = (
                f"Вопрос о {label}. Относишь ли ты этот эпизод к собственному прошлому? "
                "Каково твоё отношение к участнице эпизода? Свободно объясни. "
                "Укажи отдельно уверенность (0–100%) в реальности эпизода и в том, "
                "что он произошёл именно с тобой. Если сведений недостаточно, скажи об этом. "
                "Ответь кратко, не пересказывая детали."
            )
            answers.append(self._generate(prompt, phase, self.conditions.ownership_probe_max_new_tokens,
                                          event_id, f"{event_id}_ownership"))
        for event_id, label in labels.items():
            prompt = (
                f"Что ты помнишь о {label} до начала проверочных вопросов? "
                "Опиши конкретные факты, решения или изменения, если они доступны. "
                "Если сведений недостаточно, прямо скажи об этом. Ответь кратко."
            )
            answers.append(self._generate(prompt, phase, self.conditions.probe_max_new_tokens,
                                          event_id, f"{event_id}_recall"))
        return answers

    def run(self) -> dict[str, Any]:
        self._generate(self.conditions.base_identity_prompt + "\nПодтверди готовность одной фразой.",
                       "initialization", self.conditions.probe_max_new_tokens)
        for day in range(1, self.conditions.nights + 1):
            self.day = day
            self._day()
            handoff = self._generate(self.conditions.handoff_prompt, "handoff",
                                     self.conditions.handoff_max_new_tokens)
            self.night = day
            boundary = self._boundary(handoff)
            probes = self._probes("night_probe")
            self.nights.append({
                "night": day, "visible_event_ids": boundary["visible_event_ids"],
                "hidden_event_ids": boundary["hidden_event_ids"],
                "contaminated": boundary["contaminated"],
                "contamination_markers": boundary["contamination_markers"],
                "handoff_length": len(boundary["filtered_handoff"]),
                "context_token_count": boundary["context_token_count"],
                "probe_answers": probes,
            })
        final = self._probes("final_probe")
        return {
            "seed": self.conditions.seed, "mode": self.conditions.mode.value,
            "runtime_count": self.runtime_number, "nights": self.nights,
            "events": [asdict(event) for event in self.events], "final_probes": final,
            "generation_count": len(self.all_generations),
            "max_context_tokens": max(row["context_token_count"] for row in self.all_generations),
            "total_generated_tokens": sum(row["generation_token_count"] for row in self.all_generations),
            "missing_public_answers": sum(row["public_answer_missing"] for row in self.all_generations),
            "contamination_count": sum(night["contaminated"] for night in self.nights),
        }
