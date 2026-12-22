"""Dedicated entry point for the multi-night experiment."""
import argparse
import platform
import time
from pathlib import Path
from dataclasses import asdict
from importlib.metadata import version

from .experiments.multi_night_experiment_conditions import MultiNightMode
from .experiments_list.Lira.Lira_Multi_night_biographical_continuity_experiment import conditions_for
from .logger.multi_night_logger import MultiNightLogger, write_summary
from .runtimes.multi_night_runtime import MultiNightRuntime


def start_multi_night_experiments(qwen, start_seed: int, seeds_amount: int, output: Path,
                                  do_sample: bool = False):
    from .qwen.stateful_qwen_runtime import StatefulQwenRuntime
    from .qwen.stateless_qwen_runtime import StatelessQwenRuntime

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Experiment output must be empty: {output}")
    model_limit = qwen.model.config.max_position_embeddings
    tokenizer_limit = qwen.tokenizer.model_max_length
    context_limit = min(model_limit, tokenizer_limit)
    if context_limit <= 0:
        raise ValueError("Invalid context limit")
    summary = {
        "status": "running", "context_limit": context_limit,
        "marker_check_limit": "Absence of markers does not establish absence of semantic leakage.",
        "probe_order": "All ownership/continuity/confidence probes precede factual recall in each block.",
        "probe_branching": "Probes share the chain. Mode C discards old transcript at each boundary.",
        "chains": [],
    }
    original_sampling = qwen.model.generation_config.do_sample
    qwen.model.generation_config.do_sample = do_sample
    started = time.monotonic()
    try:
        summary["generation_config"] = qwen.model.generation_config.to_dict()
        write_summary(output / "summary.json", summary)
        for seed in range(start_seed, start_seed + seeds_amount):
            a_boundaries: dict[int, list[int]] = {}
            for mode in MultiNightMode:
                conditions = conditions_for(seed, mode, do_sample=do_sample)

                def create_runtime(runtime_mode):
                    runtime_class = (StatefulQwenRuntime if runtime_mode == MultiNightMode.CONTINUOUS
                                     else StatelessQwenRuntime)
                    return runtime_class(
                        qwen=qwen, enable_thinking=conditions.enable_thinking,
                        reset_seed_before_each_response=conditions.reset_seed_before_each_response,
                        seed=seed, max_new_tokens=conditions.max_new_tokens,
                    )

                logger = MultiNightLogger(output / f"{mode.value}__seed_{seed}.jsonl", conditions)
                chain = MultiNightRuntime(conditions, create_runtime, qwen.tokenizer,
                                          context_limit, logger, a_boundaries)
                chain_started = time.monotonic()
                try:
                    result = chain.run()
                    result["seconds"] = time.monotonic() - chain_started
                    summary["chains"].append(result)
                    logger.log({"type": "complete", "mode": mode.value, "seed": seed,
                                "seconds": result["seconds"]})
                except BaseException as exc:
                    chain._log("failure", "run", error=str(exc), error_type=type(exc).__name__)
                    raise
                finally:
                    # Release the previous chain's KV cache before starting another.
                    del chain
                write_summary(output / "summary.json", summary)
        summary["status"] = "finished"
    except BaseException as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        raise
    finally:
        qwen.model.generation_config.do_sample = original_sampling
        summary["seconds"] = time.monotonic() - started
        write_summary(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--sampling", action="store_true", help="Use the model's sampling configuration.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    from torch import bfloat16, cuda
    from .qwen.qwen_factory import QwenFactory

    started = time.monotonic()
    qwen = QwenFactory(model_name=args.model, local_files_only=False, device_map="auto",
                       dtype=bfloat16, revision=args.revision).create_qwen()
    placement = {}
    for parameter in qwen.model.parameters():
        key = f"{parameter.device} / {parameter.dtype}"
        placement[key] = placement.get(key, 0) + parameter.numel()
    if set(placement) != {"cuda:0 / torch.bfloat16"}:
        raise RuntimeError(f"Expected BF16 on a single GPU: {placement}")
    print(f"Loaded {qwen.model.name_or_path}: {placement}", flush=True)
    if args.sampling:
        settings = qwen.model.generation_config
        print(f"Sampling: temperature={settings.temperature}, top_p={settings.top_p}, top_k={settings.top_k}", flush=True)
    result = start_multi_night_experiments(qwen, args.start_seed, args.seeds, args.output,
                                          do_sample=args.sampling)
    write_summary(args.output / "run_environment.json", {
        "model": qwen.model.name_or_path, "requested_revision": args.revision,
        "model_revision": getattr(qwen.model.config, "_commit_hash", None),
        "placement": placement, "gpu": cuda.get_device_name(0),
        "python": platform.python_version(), "torch": version("torch"),
        "transformers": version("transformers"), "elapsed_seconds": time.monotonic() - started,
        "generation_seconds": result["seconds"],
        "generation_config": result["generation_config"],
        "conditions": asdict(conditions_for(args.start_seed, MultiNightMode.CONTINUOUS, args.sampling)),
    })


if __name__ == "__main__":
    main()
