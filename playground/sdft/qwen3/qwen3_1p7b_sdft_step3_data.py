from playground.data.sdft.oss260312.step_sdft_data_config0311_qwen_tokenizer import (
    Recipe0311QwenCompiledSDFTDataConfig,
)
from playground.pretrain.qwen3.qwen3_1p7b import Qwen3_1p7BConfig
from playground.sdft.qwen3.qwen3_sdft_base import Exp as BaseExp


class Exp(BaseExp):
    model_cfg = Qwen3_1p7BConfig

    data_cfg = Recipe0311QwenCompiledSDFTDataConfig

    def __init__(self):
        super().__init__()
        self.trainer_cfg.log_interval = 1
        self.trainer_cfg.micro_batch_size = 1
        self.trainer_cfg.global_batch_size = 32
        self.trainer_cfg.global_seq_length = 2048
        self.trainer_cfg.max_prompt_tokens = 1024
        self.trainer_cfg.max_completion_tokens = 1024
        self.trainer_cfg.kl_mode = "forward"
        self.trainer_cfg.num_loss_tokens_to_skip = 3
        self.model_cfg.parallel_cfg.tensor_model_parallel_size = 8

        self.data_cfg.tokenizer_path = "/oss/opensources_model/Qwen3-1.7B-Base/"

        self.scheduler_cfg.lr = 1e-5
        self.scheduler_cfg.min_lr = 1e-6
        self.scheduler_cfg.warmup_schedule = 100

        self.checkpoint_cfg.load_option.none(but=["model"])
        self.checkpoint_cfg.load_safetensors = "/oss/opensources_model/Qwen3-1.7B-Base/"
        self.checkpoint_cfg.save_safetensors = True
        self.checkpoint_cfg.save_dir = "/oss/checkpoints/"
        self.checkpoint_cfg.save_option.all()
        self.checkpoint_cfg.save_interval = 1000


if __name__ == "__main__":
    Exp().train()
