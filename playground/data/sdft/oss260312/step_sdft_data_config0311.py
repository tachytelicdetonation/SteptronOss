"""0311 unified recipe plus shared raw-json SDFT data config."""

from __future__ import annotations

from playground.data.sft.oss260312.step_sft_data_config0311 import STEP_DATA_RECIPE0311_UNIFIED
from playground.tools.compile_recipe import CompliableDatasetsConfig
from steptronoss.exp.sdft import SDFTDataConfig


class Recipe0311DatasetsConfig(CompliableDatasetsConfig):
    """Dataset config that turns the 0311 unified dialogs into SDFT prompt pairs."""

    tokenizer_path: str = ""
    """Tokenizer path used by raw loading and compilation."""

    def get_recipe(self):
        return STEP_DATA_RECIPE0311_UNIFIED

    def get_dataset(self, filelist, template):
        from steptronoss.data.datasets.stepchat_dataset import StepChatJsonDataset

        return StepChatJsonDataset(filelist=filelist, template=template)

    def get_template(self):
        from steptronoss.data.chat_templates.self_distillation_template import SelfDistillationTemplate
        from steptronoss.tokenizer.hf_compat_tokenizer import load_hf_tokenizer

        if not self.tokenizer_path:
            raise ValueError("Recipe0311DatasetsConfig.tokenizer_path must be set before raw SDFT loading or compile.")

        tokenizer = load_hf_tokenizer(self.tokenizer_path, trust_remote_code=True)
        return SelfDistillationTemplate(tokenizer=tokenizer)

    def get_sample_meta_extractor(self):
        return lambda x: int(len(x["teacher_prompt_tokens"]) + x["target_completion_tokens"])


class Recipe0311SDFTDataConfig(SDFTDataConfig):
    """Ready-to-use SDFT data config over raw 0311 unified json files."""

    dataset_cfg = Recipe0311DatasetsConfig
