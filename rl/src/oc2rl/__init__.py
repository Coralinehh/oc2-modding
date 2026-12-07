"""Overcooked! 2 强化学习观测编码器和环境，定义见 doc/rl_obs_encoding.zh-CN.md。"""

from .bridge import BridgeError, GameBridge
from .encoder import NO_ENTITY_ID, Observation, T, encode, merge_stacks
from .env import OC2Env, actions_to_onehot
from .expert import ExpertConfig, GoalExpertPolicy, KitchenGrid, TargetSelector, parse_obs
from .model import BackboneOutput, BiasedTransformer, OC2Backbone, OC2Net
from .schema import (
    CHEF_SCHEMA,
    CODE_LIMIT,
    ENTITY_SCHEMAS,
    GLOBAL_SCHEMA,
    ITEM_SCHEMA,
    LOOSE_SCHEMA,
    ORDER_SCHEMA,
    STATION_SCHEMA,
    TOTAL_OBS_DIM,
    Field,
    PartSchema,
)
from .wm_data import (
    EncodedEpisode,
    MemmapWriter,
    WMMemmapStore,
    WMTransitionStore,
    align_loose_and_spawn,
    align_slots,
    encode_episode,
    encode_episode_compact,
    load_encoded_episodes,
    load_memmap_meta,
    split_episodes,
    split_memmap_episodes,
)
from .world_model import (
    EdgeHead,
    LossConfig,
    OC2Decoder,
    OC2Dynamics,
    OC2WorldModel,
    WorldModelPred,
)

__all__ = [
    "BackboneOutput", "BiasedTransformer", "BridgeError", "CHEF_SCHEMA",
    "CODE_LIMIT", "ENTITY_SCHEMAS", "EdgeHead", "EncodedEpisode",
    "ExpertConfig", "Field", "GLOBAL_SCHEMA", "GameBridge", "GoalExpertPolicy",
    "ITEM_SCHEMA", "KitchenGrid", "LOOSE_SCHEMA", "LossConfig",
    "MemmapWriter", "NO_ENTITY_ID", "OC2Backbone", "OC2Decoder", "OC2Dynamics",
    "OC2Env", "OC2Net", "OC2WorldModel", "ORDER_SCHEMA", "Observation",
    "PartSchema", "STATION_SCHEMA", "T", "TOTAL_OBS_DIM", "TargetSelector",
    "WMMemmapStore", "WMTransitionStore", "WorldModelPred",
    "actions_to_onehot", "align_loose_and_spawn", "align_slots", "encode",
    "encode_episode", "encode_episode_compact", "load_encoded_episodes",
    "load_memmap_meta", "merge_stacks", "parse_obs", "split_episodes",
    "split_memmap_episodes",
]
