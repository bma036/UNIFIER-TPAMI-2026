import copy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionBlock


class BranchLinear(nn.Linear):
    def forward(self, x, mask):
        if mask is None:
            return super().forward(x)
        frozen = F.linear(x, self.weight.detach(), self.bias.detach())
        return torch.where(mask, super().forward(x), frozen)


class ScenarioBranch(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.down = BranchLinear(width, hidden)
        self.up = BranchLinear(hidden, width)

    def forward(self, x, mask):
        return self.up(F.relu(self.down(x, mask)), mask)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, dtype=base.weight.dtype)
        self.up = nn.Linear(rank, base.out_features, bias=False, dtype=base.weight.dtype)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


def answer_logits(backbone, inputs, mask):
    hidden = backbone.model(**inputs, use_cache=False).last_hidden_state
    return backbone.lm_head(hidden[:, :-1][mask])


def answer_losses(student, teacher, labels, temperature):
    student = student.float()
    ce = F.cross_entropy(student, labels, reduction="sum")
    log_student = F.log_softmax(student / temperature, dim=-1)
    log_teacher = F.log_softmax(teacher.float() / temperature, dim=-1)
    kd = F.kl_div(log_student, log_teacher, log_target=True, reduction="sum") * temperature**2
    return ce, kd


def distributions(x, sizes, temperature):
    pooled = []
    for image in x.split(sizes):
        channel = image.mean(0, dtype=torch.float32) / temperature
        token = image.mean(1, dtype=torch.float32) / temperature
        pooled.append((channel.log_softmax(0), token.log_softmax(0)))
    return pooled


def divergence(current, target):
    return sum(F.kl_div(q, p, reduction="sum", log_target=True)
               for sample, proto in zip(current, target)
               for p, q in zip(sample, proto)) / len(current)


class Qwen25UnifierBlock(Qwen2_5_VLVisionBlock):
    def __init__(self, block, config, keys):
        nn.Module.__init__(self)
        self.norm1, self.norm2 = block.norm1, block.norm2
        self.attn, self.mlp = block.attn, block.mlp
        width = self.norm1.weight.numel()
        self.branches = nn.ModuleDict()
        self.projectors = nn.ModuleDict()
        for key in keys:
            self.branches[key] = ScenarioBranch(width, config["bottleneck_dim"])
            self.projectors[key] = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.projectors[key].weight)
        self.context = None
        self.temporal_target = None
        self.vcc = None

    def forward(self, hidden_states, cu_seqlens, **kwargs):
        x = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens=cu_seqlens, **kwargs)
        branches = []
        projected = None
        for key, branch in self.branches.items():
            mask = self.context["masks"].get(key) if self.context is not None else None
            z = branch(x, mask)
            contribution = self.projectors[key](z)
            projected = contribution if projected is None else projected + contribution
            branches.append(z)

        if self.context is not None and self.context["temporal"]:
            sizes, temp = self.context["sizes"], self.context["temperature"]
            pooled = distributions(projected, sizes, temp)
            if self.context["teacher"]:
                self.temporal_target = pooled
            else:
                self.vcc = divergence(pooled, self.temporal_target)
                if len(branches) > 1:
                    prototype = distributions(sum(branches) / len(branches), sizes, temp)
                    self.vcc = self.vcc + sum(divergence(distributions(z, sizes, temp), prototype)
                                              for z in branches) / len(branches)
        return x + self.mlp(self.norm2(x)) + projected


class Unifier(nn.Module):
    def __init__(self, config, keys, active=(), previous=None, checkpoint=None):
        super().__init__()
        name = config["model_name"]
        dtype = getattr(torch, config["dtype"])
        path = (Path(config["model_root"]) / name).resolve(strict=True)
        self.backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, dtype=dtype, attn_implementation="eager"
        )
        self.backbone.requires_grad_(False)
        language = self.backbone.model.language_model
        mode = config["language_mode"]
        self.language_spec = {"mode": mode}
        if mode == "full":
            language.requires_grad_(True)
            self.backbone.lm_head.requires_grad_(True)
        elif mode == "lora":
            rank, alpha = config["lora_rank"], config["lora_alpha"]
            self.language_spec.update(rank=rank, alpha=alpha)
            for layer in language.layers:
                attn = layer.self_attn
                attn.q_proj = LoRALinear(attn.q_proj, rank, alpha)
                attn.v_proj = LoRALinear(attn.v_proj, rank, alpha)
        elif mode != "frozen":
            raise ValueError(f"Unknown language_mode {mode}")
        visual = self.backbone.model.visual
        visual.merger.requires_grad_(True)
        visual.blocks = nn.ModuleList(Qwen25UnifierBlock(b, config, keys) for b in visual.blocks)
        self.keys, self.active = list(keys), list(active)
        self.vcc_weight = config["vcc_weight"]
        self.output_kd_weight = config["output_kd_weight"] if previous else 0
        self.output_kd_temperature = config["output_kd_temperature"] if previous else None
        self.kd_chunk_size = config["kd_chunk_size"]
        self.teacher = None
        if checkpoint is not None:
            params = dict(self.adapter_parameters())
            if checkpoint["model_name"] != name:
                raise ValueError("Checkpoint backbone mismatch")
            if checkpoint["language"] != self.language_spec:
                raise ValueError("Checkpoint language configuration mismatch")
            expected = {n for n in params if n.startswith(("visual.", "language."))
                        or n.split(".")[2] in checkpoint["keys"]}
            if set(checkpoint["weights"]) != expected:
                raise ValueError("Checkpoint adapter parameters mismatch")
            with torch.no_grad():
                for n, weight in checkpoint["weights"].items():
                    params[n].copy_(weight)
        for block in visual.blocks:
            for key, branch in block.branches.items():
                branch.requires_grad_(key in active)
                block.projectors[key].requires_grad_(key in active)
        visual.to(dtype=dtype)
        if previous:
            self.teacher = copy.deepcopy(self.backbone if self.output_kd_weight else visual)
            old_visual = self.teacher.model.visual if self.output_kd_weight else self.teacher
            for block in old_visual.blocks:
                for key in set(keys) - set(previous):
                    del block.branches[key]
                    del block.projectors[key]
            self.teacher.requires_grad_(False).eval()

    def adapter_parameters(self):
        for i, block in enumerate(self.backbone.model.visual.blocks):
            for name, param in block.named_parameters():
                if name.startswith(("branches.", "projectors.")):
                    yield f"{i}.{name}", param
        for name, param in self.backbone.named_parameters():
            if name.startswith("model.visual.merger."):
                yield name.removeprefix("model."), param
            elif param.requires_grad and name.startswith(("model.language_model.", "lm_head.")):
                yield f"language.{name}", param

    def forward(self, scenes, temperature, **inputs):
        visual = self.backbone.model.visual
        grid = inputs["image_grid_thw"]
        sizes = grid.prod(-1).tolist()
        masks = {}
        if len(self.active) > 1:
            for key in self.active:
                masks[key] = torch.cat([torch.full((n, 1), s == key, device=grid.device, dtype=torch.bool)
                                        for n, s in zip(sizes, scenes)])
        context = dict(sizes=sizes, temperature=temperature, masks=masks,
                       temporal=self.teacher is not None, teacher=False)
        if self.teacher is not None:
            self.teacher.eval()
            old_visual = self.teacher.model.visual if self.output_kd_weight else self.teacher
            for block in old_visual.blocks:
                block.context = dict(context, masks={}, teacher=True)
            with torch.no_grad():
                if self.output_kd_weight:
                    labels = inputs.pop("labels")[:, 1:]
                    mask = labels != -100
                    targets = labels[mask]
                    teacher_logits = answer_logits(self.teacher, inputs, mask)
                else:
                    old_visual(inputs["pixel_values"].to(visual.dtype), grid_thw=grid)
            for current, old in zip(visual.blocks, old_visual.blocks):
                current.temporal_target = old.temporal_target
                old.temporal_target = None
        for block in visual.blocks:
            block.context = context
        if self.output_kd_weight:
            logits = answer_logits(self.backbone, inputs, mask)
            loss = logits.new_zeros((), dtype=torch.float32)
            chunks = zip(logits.split(self.kd_chunk_size), teacher_logits.split(self.kd_chunk_size),
                         targets.split(self.kd_chunk_size))
            for student, teacher, target in chunks:
                ce, kd = activation_checkpoint(answer_losses, student, teacher, target, self.output_kd_temperature,
                                               use_reentrant=False)
                loss = loss + ce + self.output_kd_weight * kd
            loss = loss / targets.numel()
        else:
            loss = self.backbone(**inputs, use_cache=False).loss
        if self.teacher is not None:
            loss = loss + self.vcc_weight * sum(b.vcc for b in visual.blocks) / len(visual.blocks)
        for block in visual.blocks:
            block.context = block.temporal_target = block.vcc = None
        return loss
