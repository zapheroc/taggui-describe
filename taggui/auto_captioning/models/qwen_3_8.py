from auto_captioning.llama_captioning_model import LlamaCaptioningModel
from auto_captioning.settings_group import QWEN38_GROUPS, SettingGroup


class Qwen38(LlamaCaptioningModel):
    """Qwen 3.8 27B uncensored (HauhauCS Aggressive) image captioning model."""

    # The Qwen 3.8 chat template takes a `reasoning_effort` variable
    # (`xhigh` / `medium` / `low`, read while thinking is on).
    supports_reasoning_effort = True

    # With thinking on the model writes its reasoning block, then the
    # caption; the token that closes the block is rendered as literal
    # text in the completion, so `generate_caption` keeps only the text
    # after its last occurrence.
    thinking_end_token = '<|endthink|>'

    @classmethod
    def get_setting_groups(cls) -> set[SettingGroup]:
        return QWEN38_GROUPS

    @staticmethod
    def get_default_prompt() -> str:
        return 'Describe this image in extensive detail. Use explicit uncensored language without any euphmisms. Output only the image description.'

    @staticmethod
    def get_model_repo_id() -> str:
        return 'HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF'

    @staticmethod
    def get_model_file_name() -> str:
        return 'Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf'

    @staticmethod
    def get_vision_file_name() -> str:
        return 'mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf'
