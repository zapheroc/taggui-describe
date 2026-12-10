"""
The llama.cpp backend's load and thinking settings
(`auto_captioning/llama_settings.py`): the KV cache type mapping, the
lenient settings reader, the per-model defaults, the `Llama` constructor
arguments, the chat-template variables and the thinking-block
splitting. The module is pure Python (no `llama_cpp` import), so these
tests run headless under the tier-0 import isolation.
"""
from auto_captioning.llama_settings import (DEFAULT_LLAMA_SETTINGS,
                                            KV_CACHE_TYPES, REASONING_EFFORTS,
                                            build_llama_kwargs,
                                            build_template_variables,
                                            get_llama_defaults,
                                            get_llama_settings,
                                            split_thinking_block)

# The thinking-block end tokens as rendered in the completions. Built
# from parts so this file never contains the raw markers (they collide
# with markup that the tooling around this repo processes).
QWEN_END_TOKEN = '<' + '|' + 'endthink' + '|' + '>'
GEMMA_END_TOKEN = '<channel|>'


def test_kv_cache_types_are_the_ggml_type_values():
    # The values `Llama.__init__` takes as `type_k` / `type_v` (the
    # `ggml_type` enum documented in `llama_cpp/llama.py`).
    assert KV_CACHE_TYPES == {'F16': 1, 'Q4_0': 2, 'Q5_1': 7, 'Q8_0': 8}


def test_reasoning_efforts_are_the_qwen_template_values():
    # The Qwen 3.8 template raises on anything else; `xhigh` is its
    # default. Deliberately NOT the OpenAI low/medium/high set.
    assert REASONING_EFFORTS == ['xhigh', 'medium', 'low']


class TestGetLlamaSettings:

    def test_a_missing_section_is_filled_with_the_defaults(self):
        assert get_llama_settings({}) == DEFAULT_LLAMA_SETTINGS
        assert get_llama_settings({'llama_settings': None}) \
            == DEFAULT_LLAMA_SETTINGS

    def test_present_values_override_the_defaults(self):
        merged = get_llama_settings(
            {'llama_settings': {'n_ctx': 8192, 'enable_thinking': True}})
        assert merged['n_ctx'] == 8192
        assert merged['enable_thinking'] is True
        # The untouched keys keep their defaults.
        assert merged['n_gpu_layers'] == -1
        assert merged['kv_cache_type'] == 'Q8_0'
        assert merged['reasoning_effort'] == 'xhigh'

    def test_the_input_is_not_mutated(self):
        caption_settings = {'llama_settings': {'n_ctx': 1024}}
        get_llama_settings(caption_settings)
        assert caption_settings['llama_settings'] == {'n_ctx': 1024}


class TestGetLlamaDefaults:

    def test_the_known_models(self):
        assert get_llama_defaults(
            'llmfan46/gemma-4-31B-it-uncensored-heretic') == \
            {'n_ctx': 4096, 'gpu_layers_max': 60}
        assert get_llama_defaults('HauhauCS/Qwen3.8-27B-Uncensored') == \
            {'n_ctx': 8192, 'gpu_layers_max': 64}

    def test_an_unknown_id_gets_the_safe_fallback(self):
        assert get_llama_defaults('owner/unknown-llama-model') == {
            'n_ctx': DEFAULT_LLAMA_SETTINGS['n_ctx'], 'gpu_layers_max': None}

    def test_the_result_is_not_the_shared_constant(self):
        # Callers may mutate the result without leaking into the next.
        defaults = get_llama_defaults('HauhauCS/Qwen3.8-27B-Uncensored')
        defaults['n_ctx'] = 1
        assert get_llama_defaults('HauhauCS/Qwen3.8-27B-Uncensored')['n_ctx'] \
            == 8192

    def test_the_dispatch_agrees_with_the_group_dispatch(self):
        # Every id that shows the llama rows (per `get_setting_groups`)
        # must have a known layer count, so the form never applies a
        # default for a model whose rows it does not show.
        from auto_captioning.models_list import MODELS, get_setting_groups
        from auto_captioning.settings_group import (LLAMA_GROUPS,
                                                    QWEN38_GROUPS)
        for model_id in MODELS:
            if get_setting_groups(model_id) in (LLAMA_GROUPS, QWEN38_GROUPS):
                defaults = get_llama_defaults(model_id)
                assert defaults['gpu_layers_max'] is not None, model_id
                assert 512 <= defaults['n_ctx'] <= 262144, model_id


class TestBuildLlamaKwargs:

    def test_it_maps_the_settings_to_llama_constructor_kwargs(self):
        kwargs = build_llama_kwargs({'n_ctx': 16384, 'n_gpu_layers': 12,
                                     'kv_cache_type': 'Q5_1'})
        assert kwargs == {'n_ctx': 16384, 'n_gpu_layers': 12,
                          'flash_attn': True, 'verbose': False,
                          'type_k': 7, 'type_v': 7}

    def test_missing_keys_use_the_defaults(self):
        kwargs = build_llama_kwargs({})
        assert kwargs['n_ctx'] == DEFAULT_LLAMA_SETTINGS['n_ctx']
        assert kwargs['n_gpu_layers'] == -1
        # The default KV cache is Q8_0 (ggml type 8) for both caches.
        assert kwargs['type_k'] == 8
        assert kwargs['type_v'] == 8

    def test_flash_attn_is_always_on(self):
        # The quantized KV cache types require it.
        for name in KV_CACHE_TYPES:
            assert build_llama_kwargs(
                {'kv_cache_type': name})['flash_attn'] is True

    def test_an_unknown_kv_cache_type_falls_back_to_the_default(self):
        kwargs = build_llama_kwargs({'kv_cache_type': 'Q1_K'})
        assert kwargs['type_k'] == KV_CACHE_TYPES[
            DEFAULT_LLAMA_SETTINGS['kv_cache_type']]
        assert kwargs['type_v'] == kwargs['type_k']


class TestBuildTemplateVariables:

    def test_thinking_off_only_passes_enable_thinking(self):
        # Even for a model that takes an effort: the template reads the
        # effort in the thinking branch only, so it is not passed with
        # thinking off.
        assert build_template_variables({'enable_thinking': False}, True) == \
            {'enable_thinking': False}

    def test_thinking_on_without_effort_support(self):
        assert build_template_variables({'enable_thinking': True}, False) == \
            {'enable_thinking': True}

    def test_thinking_on_with_effort_support(self):
        assert build_template_variables(
            {'enable_thinking': True, 'reasoning_effort': 'medium'}, True) == \
            {'enable_thinking': True, 'reasoning_effort': 'medium'}

    def test_the_effort_falls_back_to_the_default_when_thinking_is_on(self):
        variables = build_template_variables({'enable_thinking': True}, True)
        assert variables['reasoning_effort'] == 'xhigh'

    def test_an_unknown_effort_falls_back_to_the_default(self):
        # The template would raise on a value it does not know.
        variables = build_template_variables(
            {'enable_thinking': True, 'reasoning_effort': 'high'}, True)
        assert variables['reasoning_effort'] == 'xhigh'

    def test_a_missing_enable_thinking_defaults_to_off(self):
        assert build_template_variables({}, True) == {'enable_thinking': False}


class TestSplitThinkingBlock:

    def test_the_qwen_marker(self):
        raw = ('Let me look at the image carefully. It shows a cat '
               + QWEN_END_TOKEN + ' A cat sitting on a mat.')
        assert split_thinking_block(raw, QWEN_END_TOKEN) == (
            'Let me look at the image carefully. It shows a cat',
            'A cat sitting on a mat.')

    def test_an_immediately_closed_block_yields_the_caption(self):
        # Thinking off primes the template with an empty thinking block;
        # a completion starting with the close token is just the caption.
        raw = QWEN_END_TOKEN + '\nA cat.'
        assert split_thinking_block(raw, QWEN_END_TOKEN) == ('', 'A cat.')

    def test_it_splits_at_the_last_marker(self):
        raw = 'first' + QWEN_END_TOKEN + 'second' \
            + QWEN_END_TOKEN + 'third'
        assert split_thinking_block(raw, QWEN_END_TOKEN) == (
            'first' + QWEN_END_TOKEN + 'second', 'third')

    def test_the_gemma_marker(self):
        raw = ('<|channel>thought\nThe image shows a dog.'
               + GEMMA_END_TOKEN + '\nA dog in a field.')
        assert split_thinking_block(raw, GEMMA_END_TOKEN) == (
            '<|channel>thought\nThe image shows a dog.',
            'A dog in a field.')

    def test_no_marker_keeps_the_text_as_the_caption(self):
        raw = 'A plain caption.'
        assert split_thinking_block(raw, QWEN_END_TOKEN) == ('', raw)

    def test_thinking_that_never_closes_keeps_the_text_as_the_caption(self):
        # A generation cut off inside the block has no end token; the
        # text is ambiguous (caption or reasoning) and is kept (and
        # flagged in the console by the caller).
        raw = 'The model ran out of tokens mid-thought, no closing token.'
        assert split_thinking_block(raw, QWEN_END_TOKEN) == ('', raw)

    def test_nothing_after_the_marker_yields_no_caption(self):
        # The generation ended exactly at the close token: the text is
        # reasoning, so the caption is empty and the caller saves nothing.
        raw = 'A long thought' + QWEN_END_TOKEN
        assert split_thinking_block(raw, QWEN_END_TOKEN) \
            == ('A long thought', '')

    def test_whitespace_after_the_marker_yields_no_caption(self):
        raw = 'A long thought' + QWEN_END_TOKEN + '  \n '
        assert split_thinking_block(raw, QWEN_END_TOKEN) \
            == ('A long thought', '')

    def test_none_token_keeps_the_text_as_the_caption(self):
        assert split_thinking_block('anything', None) == ('', 'anything')
