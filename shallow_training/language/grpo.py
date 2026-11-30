"""Train Ouro or Dory at a fixed depth using group-relative policy optimization."""
import argparse
import json
import random
import time
from pathlib import Path

from shallow_training.language.looped import depth_dir, dory_checkpoint_name, family, looped_block
from shallow_training.language.tasks import load


def time_budget(hours, path):
    """Trainer callback: stop after `hours` of training wall-clock (setup excluded)."""
    from transformers import TrainerCallback

    class Budget(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            self.start = time.time()

        def on_step_end(self, args, state, control, **kw):
            elapsed = (time.time() - self.start) / 3600
            if state.is_world_process_zero:
                path.write_text(json.dumps(dict(step=state.global_step, hours=elapsed, utc=time.time())))
            if elapsed >= hours:
                control.should_training_stop = True
                control.should_save = True
            return control
    return Budget()


def drift_guard(limit, window, path):
    """Trainer callback: fail the run when vLLM's sampling log-probs drift from the trainer's (TRL's
    sampling/sampling_logp_difference/mean, averaged over the last `window` logged steps, above `limit`
    nats per token): the rollouts no longer come from the policy being trained. The metric is gathered
    over ranks before logging, so every rank stops at the same step."""
    from transformers import TrainerCallback

    class Guard(TrainerCallback):
        def __init__(self):
            self.seen = []

        def on_log(self, args, state, control, logs=None, **kw):
            value = (logs or {}).get("sampling/sampling_logp_difference/mean")
            if value is None:
                return
            self.seen.append(value)
            recent = self.seen[-window:]
            if len(recent) == window and sum(recent) / window > limit:
                if state.is_world_process_zero:
                    path.write_text(json.dumps(dict(step=state.global_step, recent=recent, limit=limit, utc=time.time())))
                raise RuntimeError(f"vLLM/trainer log-prob drift {recent} above {limit} at step {state.global_step}")
    return Guard()


def keep_trained_weights(trainer):
    """Keep colocated vLLM rollouts synchronized with the latest trained weights."""
    gen = trainer.vllm_generation
    rpc = gen.llm.collective_rpc

    def collective_rpc(method, *args, **kwargs):
        if method == "reload_weights":
            gen.sync_weights()
            return []
        return rpc(method, *args, **kwargs)
    gen.llm.collective_rpc = collective_rpc


def load_policy(path, remote, scope):
    """FP32 master weights (bf16 autocast in training): at lr ~1e-6, bf16 weights would round
    most updates away. Ouro's exit gate is frozen: with every loop run, it gets no gradient.
    scope "looped" trains only the block every loop reuses (Dory's recurrent layers; FP32
    Adam on all 4B Dory weights does not fit next to vLLM on one 80 GB GPU)."""
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=remote, dtype=torch.float32)
    if scope == "looped":
        model.requires_grad_(False)
        for p in looped_block(model):
            p.requires_grad_(True)
    elif scope != "all":
        raise ValueError(f"train_scope must be all or looped, not {scope}")
    gate = getattr(getattr(model, "model", None), "early_exit_gate", None)
    if gate is not None:
        gate.requires_grad_(False)
    if model.config.model_type == "dory":
        fold_dory_logit_scale(model)
    return model


def fold_dory_logit_scale(model):
    """TRL's fused LM head computes log-probs from lm_head.weight (and a scalar config scale), so it misses
    Dory's per-token logit_scale / initializer_range (~x114) and sees a near-uniform distribution. With the
    head frozen, fold that factor into the weight and set logit_scale so it becomes 1: Dory's forward,
    vLLM (after weight sync) and the fused head then all give the original logits."""
    import torch
    head = model.lm_head
    if head.weight.requires_grad or head.logit_scale.requires_grad:
        raise ValueError("Folding Dory's logit scale needs a frozen LM head (train_scope looped)")
    with torch.no_grad():
        head.weight.mul_((head.logit_scale.float() * head.logit_scale_factor)[:, None].to(head.weight.dtype))
        head.logit_scale.fill_(1 / head.logit_scale_factor)


def dory_weight_sync(trainer):
    """Copy weights into vLLM under the released-checkpoint names vLLM's Dory loads."""
    gen = trainer.vllm_generation
    fix = gen._fix_param_name_to_vllm
    gen._fix_param_name_to_vllm = lambda name, extra_prefixes=None: dory_checkpoint_name(fix(name, extra_prefixes))


def mixture(root, tasks, per_task, seed):
    """Equal-size sample of each task's training rows, shuffled together."""
    rng = random.Random(seed)
    rows = []
    for task in tasks:
        pool = load(root, task, "train")
        rng.shuffle(pool)
        rows += pool[:per_task]
    rng.shuffle(rows)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", required=True)
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    run = Path(a.run_dir)
    from accelerate import PartialState
    state = PartialState()
    if state.is_main_process:
        run.mkdir(parents=True, exist_ok=False)
        (run / "config.json").write_text(json.dumps(c, indent=2))
        depth_dir(c["model"], c["loops"], run / "model_at_depth")
        rows = mixture(c["data_root"], c["tasks"], c["prompts_per_task"], c["seed"])
        (run / "train_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    state.wait_for_everyone()

    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from shallow_training.language.tasks import score

    rows = [json.loads(s) for s in (run / "train_rows.jsonl").read_text().splitlines()]
    data = Dataset.from_list([dict(prompt=[{"role": "user", "content": r["question"]}], task=r["task"],
                                   meta=json.dumps(r["meta"])) for r in rows])
    model = str(run / "model_at_depth")
    remote = family(model) == "ouro" and c.get("trust_remote_code", True)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=remote)

    def reward(completions, task, meta, **_):
        out = []
        for comp, t, m in zip(completions, task, meta):
            text = comp[-1]["content"] if isinstance(comp, list) else comp
            out.append(score(t, text, json.loads(m)))
        return out

    reward.__name__ = "task_reward"
    args = GRPOConfig(
        output_dir=str(run / "trainer"), seed=c["seed"], bf16=True, gradient_checkpointing=True,
        learning_rate=c["lr"], lr_scheduler_type="constant_with_warmup", warmup_steps=c.get("warmup_steps", 5),
        weight_decay=0.0, max_grad_norm=1.0, beta=c.get("kl", 0.0), loss_type=c.get("loss_type", "dapo"),
        num_generations=c["group_size"], per_device_train_batch_size=c["per_device_batch"],
        gradient_accumulation_steps=c["grad_accum"], max_completion_length=c["max_completion_tokens"],
        temperature=c.get("temperature", 1.0), top_p=c.get("top_p", 1.0), mask_truncated_completions=c.get("mask_truncated", False),
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=c.get("vllm_memory", 0.35),
        # vLLM would otherwise size the KV cache for the model's full context; at 4 loops that is 4x the layers
        vllm_max_model_length=c.get("vllm_max_model_length", 4096),
        # Per-token truncated IS (cap 3, the TRL default). TRL's default "sequence_mask" multiplies the token
        # ratios over a whole completion: ~0.02-nat bf16 differences between vLLM and the trainer add up over
        # ~1,700 tokens and zeroed the loss of many sequences in the Dory smoke run (mean ratio 0.47).
        vllm_importance_sampling_mode=c.get("importance_sampling_mode", "token_truncate"),
        vllm_enable_sleep_mode=True, max_steps=c.get("max_steps", 100000), save_strategy="steps", save_steps=c["save_steps"],
        save_total_limit=c.get("keep_checkpoints", 2), save_only_model=True, logging_steps=1, report_to=[],
        log_completions=False, **c.get("grpo_extra", {}))
    policy = load_policy(model, remote, c.get("train_scope", "all"))
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    if remote:  # TRL builds the colocated vLLM without trust_remote_code: make Ouro's config class known locally
        from transformers import AutoConfig
        AutoConfig.register(policy.config.model_type, type(policy.config), exist_ok=True)
    guard = drift_guard(c.get("drift_limit", 0.05), c.get("drift_window", 5), run / "drift_stop.json")
    trainer = GRPOTrainer(model=policy, reward_funcs=[reward], args=args, train_dataset=data,
                          processing_class=tokenizer, callbacks=[time_budget(c["hours"], run / "budget.json"), guard])
    if family(model) == "dory":
        dory_weight_sync(trainer)
    keep_trained_weights(trainer)
    trainer.train()
    # Training is over: the final copy is stored in bf16 (what evaluation runs in) to fit the disk cap
    import torch
    trainer.accelerator.unwrap_model(trainer.model).to(torch.bfloat16)
    trainer.save_model(str(run / "final"))
    state.wait_for_everyone()
    if state.is_main_process:
        logs = trainer.state.log_history
        (run / "log_history.json").write_text(json.dumps(logs, indent=1))
        (run / "status.json").write_text(json.dumps(dict(state="complete", steps=trainer.state.global_step,
                                                         hours=json.loads((run / "budget.json").read_text())["hours"],
                                                         trainable_params=trainable, final_dtype="bfloat16",
                                                         utc=time.time()), indent=2))


if __name__ == "__main__":
    main()
