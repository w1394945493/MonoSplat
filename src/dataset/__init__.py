from torch.utils.data import Dataset

from ..misc.step_tracker import StepTracker
from .dataset_re10k import DatasetRE10k, DatasetRE10kCfg
from .dataset_omniscene import DatasetOmniScene, DatasetOmniSceneCfg
from .types import Stage
from .view_sampler import get_view_sampler

DATASETS: dict[str, Dataset] = {
    "re10k": DatasetRE10k,
    "omniscene": DatasetOmniScene,
}


# DatasetCfg = DatasetRE10kCfg
DatasetCfg = DatasetRE10kCfg | DatasetOmniSceneCfg

def get_dataset(
    cfg: DatasetCfg,
    stage: Stage, # todo "train" "val" "test"
    step_tracker: StepTracker | None,
) -> Dataset:
    view_sampler = get_view_sampler( #! 定义view_sampler: 相关配置文件：cfg.index_path
        cfg.view_sampler,
        stage,
        cfg.overfit_to_scene is not None, # todo None
        cfg.cameras_are_circular, # todo False
        step_tracker,
    )
    # todo 定义数据集：
    return DATASETS[cfg.name](cfg, stage, view_sampler)
