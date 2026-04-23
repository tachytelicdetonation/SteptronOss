from steptronoss.exp.base_exp import (
    GradientManagerConfig,
    ProfilerConfig,
)
from steptronoss.exp.checkpointing import CheckpointConfig
from steptronoss.exp.lr_schedulers import ConstantSchedulerConfig
from steptronoss.exp.resources import TorchrunResourceConfig
from steptronoss.exp.sdft import SDFTExp, SDFTMetricConfig, SDFTTrainerConfig


class OneNodeResourceConfig(TorchrunResourceConfig):
    def __init__(self):
        super().__init__()
        self.replica = 1
        self.gpu = 8


class Exp(SDFTExp):
    log_dir = "./tensorboard_logs/"

    resource_cfg = OneNodeResourceConfig

    trainer_cfg = SDFTTrainerConfig
    optimizer_cfg = GradientManagerConfig
    scheduler_cfg = ConstantSchedulerConfig
    checkpoint_cfg = CheckpointConfig
    metric_cfg = SDFTMetricConfig
    profiler_cfg = ProfilerConfig

    def configure_optimizable(self):
        from steptronoss.utils.optimizable import set_optimization

        set_optimization(AttentionCore="flash-attn", default="torch_compile")

    def train(self):
        self.update_from_args()
        self.sanity_check()
        trainer_cls = self.trainer_cfg.get_trainer_cls()
        trainer = trainer_cls(exp=self)

        self.configure_optimizable()
        trainer.train()


if __name__ == "__main__":
    Exp().train()
