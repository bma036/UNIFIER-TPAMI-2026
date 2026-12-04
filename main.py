import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def validate(config):
    optional = set()
    if config["language_mode"] != "lora":
        optional.update(("lora_rank", "lora_alpha"))
    if config["output_kd_weight"] == 0:
        optional.update(("output_kd_temperature", "kd_chunk_size"))

    def require_values(mapping, prefix=""):
        for key, value in mapping.items():
            field = prefix + key
            if isinstance(value, dict):
                require_values(value, field + ".")
            elif value is None and field not in optional:
                raise ValueError(f"Missing configuration value: {field}")

    require_values(config)
    if config["language_mode"] not in ("full", "lora", "frozen"):
        raise ValueError("Invalid language_mode")
    if config["model_name"] not in ("Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B-Instruct"):
        raise ValueError("Invalid model_name")
    training = config["training"]
    counts = {k: training[k] for k in ("epochs", "init_epochs", "per_device_batch_size", "gradient_accumulation_steps")}
    counts.update(num_gpus=config["num_gpus"], bottleneck_dim=config["bottleneck_dim"])
    if config["language_mode"] == "lora":
        counts["lora_rank"] = config["lora_rank"]
    if config["output_kd_weight"]:
        counts["kd_chunk_size"] = config["kd_chunk_size"]
    for key, value in counts.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"Expected a positive integer for {key}")
    for key in ("vcc_weight", "output_kd_weight", "temperature_start", "temperature_end",
                "output_kd_temperature", "lora_alpha"):
        if key in optional:
            continue
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
        if key not in ("vcc_weight", "output_kd_weight") and value == 0:
            raise ValueError(f"Expected a positive {key}")
    if not isinstance(config["data_stream"], list) or not config["data_stream"]:
        raise ValueError("Expected a nonempty data_stream")
    for stage, entry in enumerate(config["data_stream"], 1):
        for key in ("scenes", "batches"):
            items = entry[key]
            if not isinstance(items, list) or not items or not all(isinstance(s, str) and s for s in items):
                raise ValueError(f"Invalid {key} in stage {stage}")
        scenes = entry["scenes"]
        if len(set(scenes)) != len(scenes) or any("." in scene for scene in scenes):
            raise ValueError(f"Invalid scene names in stage {stage}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    path = parser.parse_args().config.resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    validate(config)
    output = path.parent / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("train.py")
    for stage in range(len(config["data_stream"])):
        subprocess.run([
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nproc-per-node", str(config["num_gpus"]), str(script),
            "--config", str(path), "--stage", str(stage),
        ], check=True)


if __name__ == "__main__":
    main()
