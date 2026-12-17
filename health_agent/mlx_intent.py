import json
import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from .router import INTENT_CHOICES


def _bigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[\W_]+", "", text.lower())
    return {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}


class IntentExamples:
    """Retrieve one close Chinese example, never a decision or a tool argument."""

    def __init__(self, path: Path):
        self.rows = []
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                text, label = row["text"], row["choice"]
                if label not in INTENT_CHOICES or not isinstance(text, str) or not 1 <= len(text) <= 160:
                    raise ValueError("意图例句需要中文短句和五类标签之一。")
                if not row.get("recent"):
                    self.rows.append((_bigrams(text), label, text))

    def augment(self, payload: dict) -> dict:
        query = _bigrams(payload["text"])
        if len(query) < 3:
            return payload
        best, match = 0.55, None
        for grams, label, text in self.rows:
            overlap = len(query & grams)
            score = 2 * overlap / (len(query) + len(grams))
            if overlap >= 3 and score > best:
                best, match = score, (label, text)
        if not match:
            return payload
        others = [pair for pair in payload["examples"] if pair[0] != match[0]]
        return {**payload, "examples": [match, *others[:2]]}


def _apply_qwen_peft(model, adapter: Path) -> None:
    """Load the Q/V PEFT adapter produced by train_cuda into MLX for inference."""
    import mlx.core as mx
    from mlx_lm.tuner.lora import LoRALinear

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    layers = config.get("layers_to_transform")
    if (config.get("peft_type") != "LORA" or set(config.get("target_modules", [])) != {"q_proj", "v_proj"}
            or any(config.get(key) for key in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern"))
            or not layers or not set(layers) <= set(range(len(model.layers)))):
        raise ValueError("需要与 Qwen3 基座匹配的 Q/V LoRA 适配器。")
    weights = mx.load(str(adapter / "adapter_model.safetensors"))
    rank = config["r"]
    for index in layers:
        attn = model.layers[index].self_attn
        for name in ("q_proj", "v_proj"):
            prefix = f"base_model.model.model.layers.{index}.self_attn.{name}"
            layer = LoRALinear.from_base(getattr(attn, name), r=rank, scale=config["lora_alpha"] / rank)
            # PEFT stores (out, in) matrices. MLX multiplies row vectors on the right.
            for part in ("A", "B"):
                key = f"{prefix}.lora_{part}.weight"
                field = f"lora_{part.lower()}"
                if key not in weights or weights[key].T.shape != getattr(layer, field).shape:
                    raise ValueError(f"适配器缺少权重或维度不匹配：{key}")
                setattr(layer, field, weights.pop(key).T)
            setattr(attn, name, layer)
    if weights:
        raise ValueError("适配器包含未加载的额外参数。")
    model.eval()


def load_model(base: Path, adapter: Path | None = None):
    from mlx_lm import load

    peft = adapter is not None and (adapter / "adapter_model.safetensors").is_file()
    model, tokenizer = load(str(base), adapter_path=str(adapter) if adapter and not peft else None)
    if peft:
        _apply_qwen_peft(model, adapter)
    tokenizer.chat_template = "{% set enable_thinking = false %}" + tokenizer.chat_template
    return model, tokenizer


class MlxIntent:
    """Run the Qwen3 intent classifier locally, optionally with a LoRA adapter."""

    def __init__(self, base: Path, adapter: Path | None = None, *, closed_choice: bool = False,
                 examples: Path | None = None):
        self.examples = IntentExamples(examples) if examples else None
        # MLX streams belong to the creating thread. FastAPI can run consecutive
        # requests in different workers, so load and run on one dedicated thread.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qibu-intent")
        self.model, self.tokenizer = self._worker.submit(load_model, base, adapter).result()
        self._peft = bool(adapter and (adapter / "adapter_model.safetensors").is_file())
        self.closed_choice = closed_choice or self._peft
        self._system_tokens = None
        self._system_cache = None

    def choose(self, system: str, payload: dict, choices: tuple[str, ...]) -> str | None:
        return self._worker.submit(self._choose, system, payload, choices).result()

    def _choose(self, system: str, payload: dict, choices: tuple[str, ...]) -> str | None:
        if self.examples:
            payload = self.examples.augment(payload)
        messages = [
            {"role": "system", "content": system + "\n可选 JSON 值：" + "、".join(choices)},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
        if len(prompt) > 512:
            return None
        if self.closed_choice:
            return self._choose_closed(prompt, choices, messages[0])

        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        answer = ""
        for chunk in stream_generate(self.model, self.tokenizer, prompt, max_tokens=24, sampler=make_sampler(temp=0)):
            answer += chunk.text
            if "}" in answer:
                break
        try:
            result = json.loads(answer.strip())
            if isinstance(result, dict) and set(result) == {"choice"} and result["choice"] in choices:
                return result["choice"]
        except (ValueError, TypeError):
            pass
        return None

    def _choose_closed(self, prompt: list[int], choices: tuple[str, ...], system_message: dict) -> str:
        import mlx.core as mx
        from mlx_lm.generate import generate_step

        answers = [self.tokenizer.encode(json.dumps({"choice": choice}, separators=(",", ":")),
                                         add_special_tokens=False) for choice in choices]
        prefix = []
        for tokens in zip(*answers):
            if len(set(tokens)) != 1:
                break
            prefix.append(tokens[0])
        branches = [answer[len(prefix)] for answer in answers]
        if len(set(branches)) != len(choices):
            raise ValueError("The five intent labels must have distinct tokens after the shared JSON prefix.")
        if self._peft:
            from mlx_lm.models.cache import make_prompt_cache

            # The shared cache ends before the first user token. Each turn gets
            # its own copy so no conversation state crosses session boundaries.
            tokens = self.tokenizer.apply_chat_template([system_message], add_generation_prompt=False,
                                                        tokenize=True, return_dict=False)
            cache = None
            if tokens and prompt[:len(tokens)] == tokens:
                if tokens != self._system_tokens:
                    cache = make_prompt_cache(self.model)
                    self.model.model(mx.array([tokens]), cache=cache)
                    mx.eval([layer.state for layer in cache])
                    self._system_tokens, self._system_cache = tokens, cache
                cache = deepcopy(self._system_cache)
                prompt = prompt[len(tokens):]
            # Match train_cuda.scores: only project the final hidden state.
            hidden = self.model.model(mx.array([prompt + prefix]), cache=cache)[:, -1, :]
            head = self.model.model.embed_tokens.as_linear if self.model.args.tie_word_embeddings else self.model.lm_head
            return choices[mx.argmax(head(hidden)[0, mx.array(branches)]).item()]
        _, logprobs = next(generate_step(mx.array(prompt + prefix), self.model, max_tokens=1))
        return choices[mx.argmax(logprobs[mx.array(branches)]).item()]
