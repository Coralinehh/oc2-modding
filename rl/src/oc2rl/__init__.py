"""Overcooked! 2 强化学习观测编码器和环境，定义见 doc/rl_obs_encoding.zh-CN.md。"""

from .bridge import BridgeError, GameBridge
from .encoder import NO_ENTITY_ID, Observation, T, encode, merge_stacks
from .env import OC2Env, actions_to_onehot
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
    WMTransitionStore,
    align_loose_and_spawn,
    encode_episode,
    load_encoded_episodes,
    split_episodes,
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
    "CODE_LIMIT", "ENTITY_SCHEMAS", "EdgeHead", "EncodedEpisode", "Field",
    "GLOBAL_SCHEMA", "GameBridge", "ITEM_SCHEMA", "LOOSE_SCHEMA", "LossConfig",
    "NO_ENTITY_ID", "OC2Backbone", "OC2Decoder", "OC2Dynamics", "OC2Env",
    "OC2Net", "OC2WorldModel", "ORDER_SCHEMA", "Observation", "PartSchema",
    "STATION_SCHEMA", "T", "TOTAL_OBS_DIM", "WMTransitionStore",
    "WorldModelPred", "actions_to_onehot", "align_loose_and_spawn", "encode",
    "encode_episode", "load_encoded_episodes", "merge_stacks", "split_episodes",
]
