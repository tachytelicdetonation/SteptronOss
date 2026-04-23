"""0311 Step3.5-tokenizer compiled SDFT data config."""

from __future__ import annotations

import argparse

from playground.data.sdft.oss260312.step_sdft_data_config0311 import (
    Recipe0311DatasetsConfig,
    Recipe0311SDFTDataConfig,
)
from playground.tools.compile_recipe import CompiledDataRecipe, CompiledDatasetsConfig

COMPILED_ROOT_0311_UNIFIED_STEP3P5_TOKENIZER = "/oss/data/recipe_0311_compiled_step3p5_sdft"


class Recipe0311CompiledDatasetsConfig(CompiledDatasetsConfig):
    """Reads compiled shards for the Step3.5-tokenized SDFT path."""

    compiled_recipe = CompiledDataRecipe(
        domains={
            "general": f"{COMPILED_ROOT_0311_UNIFIED_STEP3P5_TOKENIZER}/general",
        },
        epochs={
            "general": 1,
        },
    )


class Recipe0311CompiledSDFTDataConfig(Recipe0311SDFTDataConfig):
    """Ready-to-use SDFT config for the compiled Step3.5-tokenized path."""

    dataset_cfg = Recipe0311CompiledDatasetsConfig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenizer-path",
        required=True,
        help="HF tokenizer path. It should match the tokenizer used by the target experiment.",
    )
    args = parser.parse_args()

    data_cfg = Recipe0311DatasetsConfig()
    data_cfg.tokenizer_path = args.tokenizer_path
    data_cfg.compile(COMPILED_ROOT_0311_UNIFIED_STEP3P5_TOKENIZER)
