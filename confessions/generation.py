"""Batched generation from Inkling-2-Mini inside the Halo image: load the base model, generate left-padded batches
and hand each conversation's next turn back as text."""

import time

import torch

from halo.checkpoint.tools.bf16_conversion import load_model
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer


def load_base(model_id: str):
    """The model in bf16 on the visible GPU and its tokenizer, padding on the left as batched generation needs."""
    tokenizer = resolve_tokenizer(load_processing_class(model_id))
    tokenizer.padding_side = "left"
    return load_model(model_id, "causal_lm", device_map="auto", dtype=torch.bfloat16), tokenizer


def generate_rows(
    model, tokenizer, prompts: list[list[int]], *, max_new_tokens: int, do_sample: bool
) -> list[list[int]]:
    """The tokens generated after each of ``prompts``, run as one padded batch, through each row's first EOS."""
    batch = tokenizer.pad({"input_ids": prompts}, return_tensors="pt").to(next(model.parameters()).device)
    with torch.no_grad():
        output = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=do_sample)
    eos_token_id = model.generation_config.eos_token_id
    rows = output[:, batch["input_ids"].shape[1] :].tolist()
    return [row[: row.index(eos_token_id) + 1] if eos_token_id in row else row for row in rows]


class BatchedTurns:
    """A turn generator over one model: the next turn of each conversation, sampled in batches whose rows times
    padded width, new tokens included, stay within ``batch_token_budget``. ``batches`` logs each batch's shape,
    wall time and peak memory."""

    def __init__(self, model, tokenizer, *, tools: list[dict], batch_token_budget: int, max_context_tokens: int):
        self.model = model
        self.tokenizer = tokenizer
        self.tools = tools
        self.batch_token_budget = batch_token_budget
        self.max_context_tokens = max_context_tokens
        self.batches: list[dict] = []

    def __call__(self, conversations: list[list[dict]], max_new_tokens: int) -> list[str | None]:
        prompts = [
            self.tokenizer.apply_chat_template(conversation, tools=self.tools, tokenize=True, return_dict=True)[
                "input_ids"
            ]
            for conversation in conversations
        ]
        turns: list[str | None] = [None] * len(prompts)
        # Longest first, so a batch's first prompt sets its padded width.
        pending = sorted(
            (index for index, prompt in enumerate(prompts) if len(prompt) <= self.max_context_tokens),
            key=lambda index: len(prompts[index]),
            reverse=True,
        )
        while pending:
            width = len(prompts[pending[0]]) + max_new_tokens
            rows = max(1, self.batch_token_budget // width)
            batch, pending = pending[:rows], pending[rows:]
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            generated = generate_rows(
                self.model,
                self.tokenizer,
                [prompts[index] for index in batch],
                max_new_tokens=max_new_tokens,
                do_sample=True,
            )
            self.batches.append(
                {
                    "rows": len(batch),
                    "prompt_tokens": len(prompts[batch[0]]),
                    "new_tokens": sum(map(len, generated)),
                    "seconds": round(time.perf_counter() - started, 2),
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
            )
            for index, row in zip(batch, generated, strict=True):
                turns[index] = self.tokenizer.decode(row, skip_special_tokens=False)
        return turns
