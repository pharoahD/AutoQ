import os
import random
import time
import logging
from typing import Any, Dict, Optional


def format_instruction_prompt(system_prompt: str, user_prompt: str) -> str:
    system_block = f"<<SYS>>\n{system_prompt.strip()}\n<</SYS>>\n\n" if system_prompt else ""
    return f"<s>[INST] {system_block}{user_prompt.strip()} [/INST]"


def _coerce_torch_dtype(dtype_name: str):
    import torch

    normalized = str(dtype_name).lower()
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "auto": "auto",
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return mapping[normalized]


def _trim_stop_words(text: str, stop_words: Optional[list[str]] = None) -> str:
    trimmed = text
    for stop_word in stop_words or []:
        if stop_word in trimmed:
            trimmed = trimmed.split(stop_word, 1)[0]
    return trimmed


def _infer_context_window_from_config(
    pretrained_model_name_or_path: str,
    cache_dir: Optional[str] = None,
) -> Optional[int]:
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            pretrained_model_name_or_path,
            cache_dir=cache_dir,
            token=os.getenv("HF_TOKEN"),
            trust_remote_code=True,
        )
    except Exception as exc:
        logging.warning("Could not infer context window for %s: %s", pretrained_model_name_or_path, exc)
        return None
    context_limit_candidates = []
    for attr_name in ("max_position_embeddings", "model_max_length", "seq_length", "n_positions"):
        candidate = getattr(config, attr_name, None)
        if isinstance(candidate, int) and 0 < candidate < 1_000_000:
            context_limit_candidates.append(candidate)
    return min(context_limit_candidates) if context_limit_candidates else None


def _truncate_token_ids_for_generation(
    token_ids: list[int],
    *,
    max_input_tokens: int,
    tokenizer,
) -> list[int]:
    if len(token_ids) <= max_input_tokens:
        return token_ids
    if max_input_tokens <= 0:
        return token_ids[:0]

    head_tokens = min(512, max_input_tokens // 4)
    tail_tokens = max_input_tokens - head_tokens
    if tail_tokens <= 0:
        return token_ids[-max_input_tokens:]

    truncated = token_ids[:head_tokens] + token_ids[-tail_tokens:]
    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    if bos_token_id is not None and token_ids and token_ids[0] == bos_token_id and truncated[0] != bos_token_id:
        truncated[0] = bos_token_id
    return truncated


def _build_tokenizer(
    pretrained_model_name_or_path: str,
    cache_dir: Optional[str] = None,
):
    from transformers import AutoTokenizer

    tokenizer_kwargs: Dict[str, Any] = {
        "pretrained_model_name_or_path": pretrained_model_name_or_path,
        "cache_dir": cache_dir,
        "token": os.getenv("HF_TOKEN"),
    }
    started_at = time.perf_counter()
    logging.info("Loading tokenizer: %s", pretrained_model_name_or_path)
    try:
        tokenizer = AutoTokenizer.from_pretrained(**tokenizer_kwargs)
    except ValueError as fast_exc:
        try:
            tokenizer = AutoTokenizer.from_pretrained(**tokenizer_kwargs, use_fast=False)
        except Exception as slow_exc:
            raise RuntimeError(
                "Failed to load tokenizer. This usually means either "
                "(1) the environment is missing tokenizer dependencies such as `sentencepiece` or `tiktoken`, "
                "or (2) the local model directory is missing tokenizer files. "
                f"Model path: {pretrained_model_name_or_path}. "
                "Try `python -m pip install -U sentencepiece tiktoken`, and check that the directory contains "
                "`tokenizer_config.json` plus tokenizer assets such as `tokenizer.json`, `tokenizer.model`, "
                "`vocab.json`, or `merges.txt`."
            ) from slow_exc
    logging.info(
        "Loaded tokenizer: %s (%.1fs)",
        pretrained_model_name_or_path,
        time.perf_counter() - started_at,
    )
    return tokenizer


def _render_chat_prompt(
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    *,
    apply_chat_template: bool = True,
) -> str:
    if isinstance(user_prompt, list):
        messages = user_prompt
        if not apply_chat_template:
            return "\n\n".join(
                f"{message.get('role', 'user').upper()}:\n{message.get('content', '')}"
                for message in messages
            )
        chat_template = getattr(tokenizer, "chat_template", None)
        if chat_template:
            try:
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except TypeError:
                return tokenizer.apply_chat_template(messages, tokenize=False)
        return "\n\n".join(
            f"{message.get('role', 'user').upper()}:\n{message.get('content', '')}"
            for message in messages
        )
    if not apply_chat_template:
        if system_prompt:
            return f"{system_prompt.strip()}\n\n{user_prompt.strip()}"
        return user_prompt.strip()

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False)

    return format_instruction_prompt(system_prompt, user_prompt)


class OpenAICompatibleGenerator:
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        request_timeout: int = 120,
        completion_config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
    ):
        from openai import OpenAI

        self.model_name = model_name
        self.seed = seed
        self.completion_config = completion_config or {}
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or None,
            timeout=request_timeout,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        stop_words: Optional[list[str]] = None,
    ) -> str:
        config = dict(self.completion_config)
        config["max_tokens"] = max_new_tokens
        config["temperature"] = temperature
        config["top_p"] = top_p
        if stop_words:
            config["stop"] = stop_words
        if repetition_penalty is not None:
            config["repetition_penalty"] = repetition_penalty
        if no_repeat_ngram_size is not None:
            config["no_repeat_ngram_size"] = no_repeat_ngram_size
        request_seed = self.seed if seed is None else seed
        if request_seed is not None:
            config["seed"] = request_seed

        if isinstance(user_prompt, list):
            messages = user_prompt
        else:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})

        for retry in range(5):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    **config,
                )
                return _trim_stop_words(response.choices[0].message.content, stop_words).strip()
            except Exception as exc:
                if retry == 4:
                    raise RuntimeError(f"OpenAI-compatible generation failed: {exc}") from exc
                time.sleep((2 ** retry) + random.random())
        raise RuntimeError("OpenAI-compatible generation exhausted retries.")

    def generate_batch(
        self,
        prompts: list[tuple[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
    ) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor

        if not prompts:
            return []

        def run_one(prompt: tuple[str, str]) -> str:
            system_prompt, user_prompt = prompt
            return self.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )

        max_workers = min(32, len(prompts))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(run_one, prompts))


class HFCausalLMGenerator:
    def __init__(
        self,
        pretrained_model_name_or_path: str,
        cache_dir: Optional[str] = None,
        device_map: str = "auto",
        load_in_8bit: bool = False,
        torch_dtype: str = "float16",
        seed: Optional[int] = 1,
        apply_chat_template: bool = True,
    ):
        from transformers import AutoModelForCausalLM

        self.model_name = pretrained_model_name_or_path
        self.seed = seed
        self.apply_chat_template = apply_chat_template
        self.tokenizer = _build_tokenizer(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            cache_dir=cache_dir,
        )
        self.context_window = _infer_context_window_from_config(
            pretrained_model_name_or_path,
            cache_dir=cache_dir,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"

        resolved_dtype = _coerce_torch_dtype(torch_dtype)
        model_kwargs: Dict[str, Any] = {
            "pretrained_model_name_or_path": pretrained_model_name_or_path,
            "cache_dir": cache_dir,
            "device_map": device_map,
            "token": os.getenv("HF_TOKEN"),
        }
        # Newer transformers expects `dtype`, while some older versions only accept `torch_dtype`.
        if resolved_dtype != "auto":
            model_kwargs["dtype"] = resolved_dtype
        if load_in_8bit:
            model_kwargs["load_in_8bit"] = True

        started_at = time.perf_counter()
        logging.info(
            "Loading HF causal LM: %s (device_map=%s, dtype=%s, 8bit=%s)",
            pretrained_model_name_or_path,
            device_map,
            torch_dtype,
            load_in_8bit,
        )
        try:
            self.model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
        except TypeError as exc:
            if "dtype" not in model_kwargs:
                raise
            fallback_kwargs = dict(model_kwargs)
            fallback_kwargs["torch_dtype"] = fallback_kwargs.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(**fallback_kwargs)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        logging.info(
            "Loaded HF causal LM: %s on %s (%.1fs)",
            pretrained_model_name_or_path,
            self.device,
            time.perf_counter() - started_at,
        )
        context_limit_candidates = []
        model_limit = getattr(self.model.config, "max_position_embeddings", None)
        tokenizer_limit = getattr(self.tokenizer, "model_max_length", None)
        for candidate in (model_limit, tokenizer_limit):
            if isinstance(candidate, int) and 0 < candidate < 1_000_000:
                context_limit_candidates.append(candidate)
        self.context_window = min(context_limit_candidates) if context_limit_candidates else None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        stop_words: Optional[list[str]] = None,
    ) -> str:
        import torch
        from transformers import set_seed

        if seed is not None:
            set_seed(seed)
        elif self.seed is not None:
            set_seed(self.seed)

        prompt = _render_chat_prompt(
            self.tokenizer,
            system_prompt,
            user_prompt,
            apply_chat_template=self.apply_chat_template,
        )
        tokenize_kwargs = {"return_tensors": "pt"}
        if self.context_window is not None:
            prompt_max_length = max(1, self.context_window - max_new_tokens)
            tokenize_kwargs.update(
                {
                    "truncation": True,
                    "max_length": prompt_max_length,
                }
            )
        inputs = self.tokenizer(prompt, **tokenize_kwargs).to(self.device)
        do_sample = temperature > 0
        stopping_criteria = None
        if stop_words:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class KeywordsStoppingCriteria(StoppingCriteria):
                def __init__(self, keywords_str, tokenizer):
                    super().__init__()
                    self.current_context = []
                    self.keywords_str = keywords_str
                    self.tokenizer = tokenizer

                def __call__(self, input_ids, scores, **kwargs) -> bool:
                    if len(self.current_context) == 0:
                        self.current_context = [[] for _ in range(input_ids.shape[0])]
                    should_stop = []
                    for i in range(input_ids.shape[0]):
                        self.current_context[i].append(input_ids[i][-1].item())
                        current_context = self.tokenizer.decode(self.current_context[i])
                        should_stop.append(any(word in current_context for word in self.keywords_str))
                    return all(should_stop)

            stopping_criteria = StoppingCriteriaList(
                [KeywordsStoppingCriteria(stop_words, self.tokenizer)]
            )
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size or 0,
                stopping_criteria=stopping_criteria,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1] :]
        return _trim_stop_words(
            self.tokenizer.decode(generated, skip_special_tokens=True),
            stop_words,
        ).strip()

    def generate_batch(
        self,
        prompts: list[tuple[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
    ) -> list[str]:
        import torch
        from transformers import set_seed

        if not prompts:
            return []
        if seed is not None:
            set_seed(seed)
        elif self.seed is not None:
            set_seed(self.seed)

        rendered_prompts = [
            _render_chat_prompt(
                self.tokenizer,
                system_prompt,
                user_prompt,
                apply_chat_template=self.apply_chat_template,
            )
            for system_prompt, user_prompt in prompts
        ]
        tokenize_kwargs = {
            "return_tensors": "pt",
            "padding": True,
        }
        if self.context_window is not None:
            prompt_max_length = max(1, self.context_window - max_new_tokens)
            tokenize_kwargs.update(
                {
                    "truncation": True,
                    "max_length": prompt_max_length,
                }
            )
        inputs = self.tokenizer(rendered_prompts, **tokenize_kwargs).to(self.device)
        do_sample = temperature > 0
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size or 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        prompt_length = inputs["input_ids"].shape[1]
        return [
            self.tokenizer.decode(output[prompt_length:], skip_special_tokens=True).strip()
            for output in outputs
        ]


class VLLMGenerator:
    def __init__(
        self,
        pretrained_model_name_or_path: str,
        cache_dir: Optional[str] = None,
        torch_dtype: str = "auto",
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        trust_remote_code: bool = True,
        enforce_eager: bool = False,
        seed: Optional[int] = 1,
        apply_chat_template: bool = True,
    ):
        # Older vLLM releases inspect model classes in a subprocess. Some
        # torch/triton combinations fail there while importing torch inductor
        # through @torch.compile, even when vLLM eager mode is requested.
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
        # vLLM V1 may route sampling through FlashInfer. FlashInfer requires
        # sm75+ GPUs, while some AutoDL cards are older; default to the V0 path
        # unless the user explicitly opts back into V1/FlashInfer.
        os.environ.setdefault("VLLM_USE_V1", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        omp_threads = os.environ.get("OMP_NUM_THREADS")
        if not omp_threads or not omp_threads.isdigit() or int(omp_threads) < 1:
            os.environ["OMP_NUM_THREADS"] = "1"
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pythonpath = os.environ.get("PYTHONPATH", "")
        pythonpath_entries = [entry for entry in pythonpath.split(os.pathsep) if entry]
        if repo_root not in pythonpath_entries:
            os.environ["PYTHONPATH"] = os.pathsep.join([repo_root, *pythonpath_entries])

        from vllm import LLM

        self.model_name = pretrained_model_name_or_path
        self.seed = seed
        self.apply_chat_template = apply_chat_template
        self.tokenizer = _build_tokenizer(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            cache_dir=cache_dir,
        )
        self.context_window = _infer_context_window_from_config(
            pretrained_model_name_or_path,
            cache_dir=cache_dir,
        )

        model_kwargs: Dict[str, Any] = {
            "model": pretrained_model_name_or_path,
            "tensor_parallel_size": tensor_parallel_size,
            "pipeline_parallel_size": pipeline_parallel_size,
            "trust_remote_code": trust_remote_code,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enforce_eager": enforce_eager,
        }
        if torch_dtype and str(torch_dtype).lower() != "auto":
            model_kwargs["dtype"] = torch_dtype
        if cache_dir:
            model_kwargs["download_dir"] = cache_dir

        started_at = time.perf_counter()
        logging.info(
            "Loading vLLM: %s (tp=%s, pp=%s, dtype=%s)",
            pretrained_model_name_or_path,
            tensor_parallel_size,
            pipeline_parallel_size,
            torch_dtype,
        )
        self.llm = LLM(**model_kwargs)
        engine_model_config = getattr(getattr(self.llm, "llm_engine", None), "model_config", None)
        engine_max_model_len = getattr(engine_model_config, "max_model_len", None)
        if isinstance(engine_max_model_len, int) and engine_max_model_len > 0:
            self.context_window = engine_max_model_len
        logging.info(
            "Loaded vLLM: %s (%.1fs)",
            pretrained_model_name_or_path,
            time.perf_counter() - started_at,
        )

    def _render_prompt_token_ids(self, prompt: str, max_new_tokens: int) -> Dict[str, list[int]]:
        token_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        if self.context_window is not None:
            max_input_tokens = max(1, self.context_window - max_new_tokens)
            original_len = len(token_ids)
            token_ids = _truncate_token_ids_for_generation(
                token_ids,
                max_input_tokens=max_input_tokens,
                tokenizer=self.tokenizer,
            )
            if len(token_ids) < original_len:
                logging.warning(
                    "Truncated vLLM prompt from %s to %s tokens to fit context window %s with %s output tokens.",
                    original_len,
                    len(token_ids),
                    self.context_window,
                    max_new_tokens,
                )
        return {"prompt_token_ids": token_ids}

    def _qwen_stop_token_ids(self) -> Optional[list[int]]:
        model_name = self.model_name.lower()
        if "qwen2" in model_name:
            return [151645, 151643]
        return None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        stop_words: Optional[list[str]] = None,
    ) -> str:
        from vllm import SamplingParams

        if no_repeat_ngram_size:
            logging.warning("vLLM backend ignores no_repeat_ngram_size=%s", no_repeat_ngram_size)

        prompt = _render_chat_prompt(
            self.tokenizer,
            system_prompt,
            user_prompt,
            apply_chat_template=self.apply_chat_template,
        )
        sampling_kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "top_p": 1 if temperature == 0 else top_p,
            "max_tokens": max_new_tokens,
            "n": 1,
            "stop": stop_words or ["</s>", "<|im_end|>", "<|endoftext|>", "\n\nQuestion:"],
            "stop_token_ids": self._qwen_stop_token_ids(),
        }
        if repetition_penalty is not None:
            sampling_kwargs["repetition_penalty"] = repetition_penalty
        request_seed = self.seed if seed is None else seed
        if request_seed is not None:
            sampling_kwargs["seed"] = request_seed

        try:
            sampling_params = SamplingParams(**sampling_kwargs)
        except TypeError:
            sampling_kwargs.pop("seed", None)
            sampling_params = SamplingParams(**sampling_kwargs)

        outputs = self.llm.generate([self._render_prompt_token_ids(prompt, max_new_tokens)], sampling_params)
        if not outputs or not outputs[0].outputs:
            return ""
        return _trim_stop_words(outputs[0].outputs[0].text, stop_words).strip()

    def generate_raw_batch(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        stop_words: Optional[list[str]] = None,
    ) -> list[str]:
        """Generate from already-rendered prompts without applying a chat template."""
        from vllm import SamplingParams

        if not prompts:
            return []
        if no_repeat_ngram_size:
            logging.warning("vLLM backend ignores no_repeat_ngram_size=%s", no_repeat_ngram_size)

        rendered_prompts = [
            self._render_prompt_token_ids(prompt, max_new_tokens) for prompt in prompts
        ]
        sampling_kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "top_p": 1 if temperature == 0 else top_p,
            "max_tokens": max_new_tokens,
            "n": 1,
            "stop": stop_words
            or ["</s>", "<|im_end|>", "<|endoftext|>", "\n\nQuestion:"],
            "stop_token_ids": self._qwen_stop_token_ids(),
        }
        if repetition_penalty is not None:
            sampling_kwargs["repetition_penalty"] = repetition_penalty
        request_seed = self.seed if seed is None else seed
        if request_seed is not None:
            sampling_kwargs["seed"] = request_seed

        try:
            sampling_params = SamplingParams(**sampling_kwargs)
        except TypeError:
            sampling_kwargs.pop("seed", None)
            sampling_params = SamplingParams(**sampling_kwargs)

        outputs = self.llm.generate(rendered_prompts, sampling_params)
        outputs = sorted(outputs, key=lambda output: int(output.request_id))
        return [
            _trim_stop_words(
                output.outputs[0].text if output.outputs else "",
                stop_words,
            ).strip()
            for output in outputs
        ]

    def generate_batch(
        self,
        prompts: list[tuple[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
    ) -> list[str]:
        from vllm import SamplingParams

        if no_repeat_ngram_size:
            logging.warning("vLLM backend ignores no_repeat_ngram_size=%s", no_repeat_ngram_size)

        rendered_prompts = [
            self._render_prompt_token_ids(
                _render_chat_prompt(
                    self.tokenizer,
                    system_prompt,
                    user_prompt,
                    apply_chat_template=self.apply_chat_template,
                ),
                max_new_tokens,
            )
            for system_prompt, user_prompt in prompts
        ]
        sampling_kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "top_p": 1 if temperature == 0 else top_p,
            "max_tokens": max_new_tokens,
            "n": 1,
            "stop": ["</s>", "<|im_end|>", "<|endoftext|>", "\n\nQuestion:"],
            "stop_token_ids": self._qwen_stop_token_ids(),
        }
        if repetition_penalty is not None:
            sampling_kwargs["repetition_penalty"] = repetition_penalty
        request_seed = self.seed if seed is None else seed
        if request_seed is not None:
            sampling_kwargs["seed"] = request_seed

        try:
            sampling_params = SamplingParams(**sampling_kwargs)
        except TypeError:
            sampling_kwargs.pop("seed", None)
            sampling_params = SamplingParams(**sampling_kwargs)

        outputs = self.llm.generate(rendered_prompts, sampling_params)
        outputs = sorted(outputs, key=lambda output: int(output.request_id))
        return [
            output.outputs[0].text.strip() if output.outputs else ""
            for output in outputs
        ]


def build_generator(config: Dict[str, Any]):
    backend = config.get("backend", "openai_compatible")
    if backend == "openai_compatible":
        return OpenAICompatibleGenerator(
            model_name=config["model_name"],
            api_key=config.get("api_key"),
            base_url=config.get("base_url"),
            request_timeout=config.get("request_timeout", 120),
            completion_config=config.get("completion_config"),
            seed=config.get("seed"),
        )
    if backend == "huggingface":
        return HFCausalLMGenerator(
            pretrained_model_name_or_path=config["pretrained_model_name_or_path"],
            cache_dir=config.get("cache_dir"),
            device_map=config.get("device_map", "auto"),
            load_in_8bit=config.get("load_in_8bit", False),
            torch_dtype=config.get("torch_dtype", "float16"),
            seed=config.get("seed"),
            apply_chat_template=config.get("apply_chat_template", True),
        )
    if backend == "vllm":
        return VLLMGenerator(
            pretrained_model_name_or_path=config["pretrained_model_name_or_path"],
            cache_dir=config.get("cache_dir"),
            torch_dtype=config.get("torch_dtype", "auto"),
            tensor_parallel_size=config.get("tensor_parallel_size", 1),
            pipeline_parallel_size=config.get("pipeline_parallel_size", 1),
            gpu_memory_utilization=config.get("gpu_memory_utilization", 0.9),
            trust_remote_code=config.get("trust_remote_code", True),
            enforce_eager=config.get("enforce_eager", False),
            seed=config.get("seed"),
            apply_chat_template=config.get("apply_chat_template", True),
        )
    raise ValueError(f"Unsupported backend: {backend}. Use 'huggingface', 'vllm', or 'openai_compatible'.")


def get_generator_name(config: Dict[str, Any]) -> str:
    return (
        config.get("name")
        or config.get("model_name")
        or config.get("model_path")
        or config.get("pretrained_model_name_or_path")
        or config.get("backend", "unknown-model")
    )
