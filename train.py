import argparse
import json
import math
import os
from pathlib import Path

import deepspeed
import torch
from torch import distributed as dist
from torch.utils.data import DistributedSampler
from transformers import get_scheduler

from models.unifier import Unifier


def save_adapter(model, path, name, stage, epoch):
    rank = dist.get_rank()
    weights = {}
    for key, param in model.adapter_parameters():
        with deepspeed.zero.GatheredParameters([param]):
            if rank == 0:
                weights[key] = param.detach().to(device="cpu", copy=True)
    if rank == 0:
        temp = path.with_suffix(".tmp")
        torch.save(dict(model_name=name, keys=model.keys, weights=weights, language=model.language_spec,
                        stage=stage, epoch=epoch), temp)
        temp.replace(path)
    dist.barrier()


def train(config, stage, root):
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    deepspeed.init_distributed(dist_backend="nccl")
    stream = config["data_stream"]
    active = stream[stage]["scenes"]
    batches = stream[stage]["batches"]
    train_cfg = config["training"]
    epochs = train_cfg["init_epochs"] if stage == 0 else train_cfg["epochs"]
    path = root / config["output_dir"] / "adapter.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True) if stage else None
    previous = list(dict.fromkeys(s for entry in stream[:stage] for s in entry["scenes"]))
    keys = list(dict.fromkeys(previous + active))
    if stage and (checkpoint["stage"] != stage - 1 or previous != checkpoint["keys"]):
        raise ValueError("Unexpected preceding checkpoint")
    model = Unifier(config, keys, active, previous, checkpoint)
    del checkpoint
    if train_cfg["gradient_checkpointing"]:
        model.backbone.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": True}
        )
    sampler = DistributedSampler(batches, shuffle=False)
    accum = train_cfg["gradient_accumulation_steps"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=train_cfg["learning_rate"], betas=train_cfg["betas"],
                                  eps=train_cfg["eps"], weight_decay=train_cfg["weight_decay"])
    updates = epochs * math.ceil(len(sampler) / accum)
    scheduler = get_scheduler(train_cfg["lr_scheduler"], optimizer,
                              num_warmup_steps=int(updates * train_cfg["warmup_ratio"]),
                              num_training_steps=updates)
    ds = dict(train_cfg["deepspeed"])
    ds.update(train_micro_batch_size_per_gpu=train_cfg["per_device_batch_size"], gradient_accumulation_steps=accum,
              bf16={"enabled": config["dtype"] == "bfloat16"}, fp16={"enabled": config["dtype"] == "float16"})
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, lr_scheduler=scheduler, config=ds)
    engine.train()
    update = 0
    label = f"stage={stage + 1}/{len(stream)}"
    rank = dist.get_rank()
    if rank == 0:
        print(f"{label} step=0/{updates} epoch=0/{epochs}", flush=True)
    for epoch in range(epochs):
        loss_sum = torch.zeros((), device=device)
        group_loss = torch.zeros_like(loss_sum)
        for i, index in enumerate(sampler):
            inputs = torch.load(root / batches[index], map_location="cpu", weights_only=True)
            scenes = inputs.pop("scenes")
            if not 0 < len(scenes) <= train_cfg["per_device_batch_size"] or len(scenes) != inputs["input_ids"].shape[0]:
                raise ValueError(f"Invalid batch size in {batches[index]}")
            if not set(scenes).issubset(active):
                raise ValueError(f"Invalid scenes in {batches[index]}")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            group_size = min(accum, len(sampler) - (i // accum) * accum)
            boundary = i % accum + 1 == group_size
            engine.set_gradient_accumulation_boundary(boundary)
            ratio = update / max(1, updates - 1)
            temp = config["temperature_start"] + ratio * (config["temperature_end"] - config["temperature_start"])
            loss = engine(**inputs, scenes=scenes, temperature=temp)
            group_loss += loss.detach()
            engine.backward(loss * (accum / group_size))
            if boundary:
                lr = engine.optimizer.param_groups[0]["lr"]
            engine.step()
            if boundary:
                update += 1
                dist.all_reduce(group_loss, op=dist.ReduceOp.SUM)
                group_loss /= dist.get_world_size()
                loss_sum += group_loss
                if rank == 0:
                    value = group_loss.item() / group_size
                    fraction = epoch + (i + 1) / len(sampler)
                    print(f"{label} step={update}/{updates} epoch={fraction:.3f}/{epochs} "
                          f"lr={lr:.6g} loss={value:.6f}", flush=True)
                group_loss.zero_()
        value = loss_sum.item() / len(sampler)
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss in stage {stage + 1}, epoch {epoch + 1}")
        save_adapter(model, path, config["model_name"], stage, epoch + 1)
        if rank == 0:
            print(f"{label} epoch={epoch + 1}/{epochs} mean_loss={value:.6f} checkpoint saved", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", type=int, required=True)
    args = parser.parse_args()
    path = Path(args.config).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    config["model_root"] = str(path.parent / config["model_root"])
    train(config, args.stage, path.parent)
