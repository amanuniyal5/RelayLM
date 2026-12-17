from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Tensor(_message.Message):
    __slots__ = ("dtype", "shape", "data")
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    dtype: str
    shape: _containers.RepeatedScalarFieldContainer[int]
    data: bytes
    def __init__(self, dtype: _Optional[str] = ..., shape: _Optional[_Iterable[int]] = ..., data: _Optional[bytes] = ...) -> None: ...

class Ack(_message.Message):
    __slots__ = ("accepted", "current_epoch", "reason")
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    CURRENT_EPOCH_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    accepted: bool
    current_epoch: int
    reason: str
    def __init__(self, accepted: bool = ..., current_epoch: _Optional[int] = ..., reason: _Optional[str] = ...) -> None: ...

class SubmitRequest(_message.Message):
    __slots__ = ("client_request_id", "prompt", "prompt_token_ids", "max_new_tokens", "resume_from_step")
    CLIENT_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    PROMPT_TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    MAX_NEW_TOKENS_FIELD_NUMBER: _ClassVar[int]
    RESUME_FROM_STEP_FIELD_NUMBER: _ClassVar[int]
    client_request_id: str
    prompt: str
    prompt_token_ids: _containers.RepeatedScalarFieldContainer[int]
    max_new_tokens: int
    resume_from_step: int
    def __init__(self, client_request_id: _Optional[str] = ..., prompt: _Optional[str] = ..., prompt_token_ids: _Optional[_Iterable[int]] = ..., max_new_tokens: _Optional[int] = ..., resume_from_step: _Optional[int] = ...) -> None: ...

class TokenEvent(_message.Message):
    __slots__ = ("request_id", "step", "token_id", "text", "finished", "finish_reason", "error")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    FINISHED_FIELD_NUMBER: _ClassVar[int]
    FINISH_REASON_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    step: int
    token_id: int
    text: str
    finished: bool
    finish_reason: str
    error: str
    def __init__(self, request_id: _Optional[str] = ..., step: _Optional[int] = ..., token_id: _Optional[int] = ..., text: _Optional[str] = ..., finished: bool = ..., finish_reason: _Optional[str] = ..., error: _Optional[str] = ...) -> None: ...

class RequestSlot(_message.Message):
    __slots__ = ("request_id", "step", "num_tokens", "kv_length")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    NUM_TOKENS_FIELD_NUMBER: _ClassVar[int]
    KV_LENGTH_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    step: int
    num_tokens: int
    kv_length: int
    def __init__(self, request_id: _Optional[str] = ..., step: _Optional[int] = ..., num_tokens: _Optional[int] = ..., kv_length: _Optional[int] = ...) -> None: ...

class ForwardBatch(_message.Message):
    __slots__ = ("epoch", "batch_id", "slots", "token_ids", "hidden")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    BATCH_ID_FIELD_NUMBER: _ClassVar[int]
    SLOTS_FIELD_NUMBER: _ClassVar[int]
    TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    HIDDEN_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    batch_id: int
    slots: _containers.RepeatedCompositeFieldContainer[RequestSlot]
    token_ids: Tensor
    hidden: Tensor
    def __init__(self, epoch: _Optional[int] = ..., batch_id: _Optional[int] = ..., slots: _Optional[_Iterable[_Union[RequestSlot, _Mapping]]] = ..., token_ids: _Optional[_Union[Tensor, _Mapping]] = ..., hidden: _Optional[_Union[Tensor, _Mapping]] = ...) -> None: ...

class TokenOut(_message.Message):
    __slots__ = ("request_id", "step", "token_id")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    step: int
    token_id: int
    def __init__(self, request_id: _Optional[str] = ..., step: _Optional[int] = ..., token_id: _Optional[int] = ...) -> None: ...

class TokenResult(_message.Message):
    __slots__ = ("epoch", "batch_id", "tokens")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    BATCH_ID_FIELD_NUMBER: _ClassVar[int]
    TOKENS_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    batch_id: int
    tokens: _containers.RepeatedCompositeFieldContainer[TokenOut]
    def __init__(self, epoch: _Optional[int] = ..., batch_id: _Optional[int] = ..., tokens: _Optional[_Iterable[_Union[TokenOut, _Mapping]]] = ...) -> None: ...

class Credit(_message.Message):
    __slots__ = ("epoch", "from_worker", "credits")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    FROM_WORKER_FIELD_NUMBER: _ClassVar[int]
    CREDITS_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    from_worker: str
    credits: int
    def __init__(self, epoch: _Optional[int] = ..., from_worker: _Optional[str] = ..., credits: _Optional[int] = ...) -> None: ...

class HeartbeatRequest(_message.Message):
    __slots__ = ("worker_id", "role", "address", "gpu_name", "incarnation", "epoch_seen", "stats")
    class StatsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    WORKER_ID_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    ADDRESS_FIELD_NUMBER: _ClassVar[int]
    GPU_NAME_FIELD_NUMBER: _ClassVar[int]
    INCARNATION_FIELD_NUMBER: _ClassVar[int]
    EPOCH_SEEN_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    worker_id: str
    role: str
    address: str
    gpu_name: str
    incarnation: int
    epoch_seen: int
    stats: _containers.ScalarMap[str, float]
    def __init__(self, worker_id: _Optional[str] = ..., role: _Optional[str] = ..., address: _Optional[str] = ..., gpu_name: _Optional[str] = ..., incarnation: _Optional[int] = ..., epoch_seen: _Optional[int] = ..., stats: _Optional[_Mapping[str, float]] = ...) -> None: ...

class HeartbeatReply(_message.Message):
    __slots__ = ("accepted", "lease_ms", "current_epoch", "reason")
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    LEASE_MS_FIELD_NUMBER: _ClassVar[int]
    CURRENT_EPOCH_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    accepted: bool
    lease_ms: int
    current_epoch: int
    reason: str
    def __init__(self, accepted: bool = ..., lease_ms: _Optional[int] = ..., current_epoch: _Optional[int] = ..., reason: _Optional[str] = ...) -> None: ...

class KVLength(_message.Message):
    __slots__ = ("request_id", "kv_length")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    KV_LENGTH_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    kv_length: int
    def __init__(self, request_id: _Optional[str] = ..., kv_length: _Optional[int] = ...) -> None: ...

class ReconfigureRequest(_message.Message):
    __slots__ = ("epoch", "worker_id", "role", "layer_start", "layer_end", "next_hop", "is_first", "is_last", "coordinator", "keep", "restore", "checkpoint_to", "checkpoint_interval", "checkpoint_local", "run_id")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    WORKER_ID_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    LAYER_START_FIELD_NUMBER: _ClassVar[int]
    LAYER_END_FIELD_NUMBER: _ClassVar[int]
    NEXT_HOP_FIELD_NUMBER: _ClassVar[int]
    IS_FIRST_FIELD_NUMBER: _ClassVar[int]
    IS_LAST_FIELD_NUMBER: _ClassVar[int]
    COORDINATOR_FIELD_NUMBER: _ClassVar[int]
    KEEP_FIELD_NUMBER: _ClassVar[int]
    RESTORE_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_TO_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_INTERVAL_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_LOCAL_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    worker_id: str
    role: str
    layer_start: int
    layer_end: int
    next_hop: str
    is_first: bool
    is_last: bool
    coordinator: str
    keep: _containers.RepeatedCompositeFieldContainer[KVLength]
    restore: bool
    checkpoint_to: str
    checkpoint_interval: int
    checkpoint_local: bool
    run_id: str
    def __init__(self, epoch: _Optional[int] = ..., worker_id: _Optional[str] = ..., role: _Optional[str] = ..., layer_start: _Optional[int] = ..., layer_end: _Optional[int] = ..., next_hop: _Optional[str] = ..., is_first: bool = ..., is_last: bool = ..., coordinator: _Optional[str] = ..., keep: _Optional[_Iterable[_Union[KVLength, _Mapping]]] = ..., restore: bool = ..., checkpoint_to: _Optional[str] = ..., checkpoint_interval: _Optional[int] = ..., checkpoint_local: bool = ..., run_id: _Optional[str] = ...) -> None: ...

class ReleaseRequest(_message.Message):
    __slots__ = ("epoch", "request_ids")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    REQUEST_IDS_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    request_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, epoch: _Optional[int] = ..., request_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class CheckpointKV(_message.Message):
    __slots__ = ("epoch", "from_worker", "request_id", "step", "layer_start", "layer_end", "token_start", "token_end", "keys", "values")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    FROM_WORKER_FIELD_NUMBER: _ClassVar[int]
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    LAYER_START_FIELD_NUMBER: _ClassVar[int]
    LAYER_END_FIELD_NUMBER: _ClassVar[int]
    TOKEN_START_FIELD_NUMBER: _ClassVar[int]
    TOKEN_END_FIELD_NUMBER: _ClassVar[int]
    KEYS_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    from_worker: str
    request_id: str
    step: int
    layer_start: int
    layer_end: int
    token_start: int
    token_end: int
    keys: Tensor
    values: Tensor
    def __init__(self, epoch: _Optional[int] = ..., from_worker: _Optional[str] = ..., request_id: _Optional[str] = ..., step: _Optional[int] = ..., layer_start: _Optional[int] = ..., layer_end: _Optional[int] = ..., token_start: _Optional[int] = ..., token_end: _Optional[int] = ..., keys: _Optional[_Union[Tensor, _Mapping]] = ..., values: _Optional[_Union[Tensor, _Mapping]] = ...) -> None: ...

class CheckpointBatch(_message.Message):
    __slots__ = ("epoch", "from_worker", "run_id", "pieces")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    FROM_WORKER_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    PIECES_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    from_worker: str
    run_id: str
    pieces: _containers.RepeatedCompositeFieldContainer[CheckpointKV]
    def __init__(self, epoch: _Optional[int] = ..., from_worker: _Optional[str] = ..., run_id: _Optional[str] = ..., pieces: _Optional[_Iterable[_Union[CheckpointKV, _Mapping]]] = ...) -> None: ...

class CheckpointReply(_message.Message):
    __slots__ = ("accepted", "current_epoch", "held")
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    CURRENT_EPOCH_FIELD_NUMBER: _ClassVar[int]
    HELD_FIELD_NUMBER: _ClassVar[int]
    accepted: bool
    current_epoch: int
    held: _containers.RepeatedCompositeFieldContainer[KVLength]
    def __init__(self, accepted: bool = ..., current_epoch: _Optional[int] = ..., held: _Optional[_Iterable[_Union[KVLength, _Mapping]]] = ...) -> None: ...

class CheckpointQuery(_message.Message):
    __slots__ = ("layer_start", "layer_end", "run_id")
    LAYER_START_FIELD_NUMBER: _ClassVar[int]
    LAYER_END_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    layer_start: int
    layer_end: int
    run_id: str
    def __init__(self, layer_start: _Optional[int] = ..., layer_end: _Optional[int] = ..., run_id: _Optional[str] = ...) -> None: ...

class CheckpointList(_message.Message):
    __slots__ = ("held",)
    HELD_FIELD_NUMBER: _ClassVar[int]
    held: _containers.RepeatedCompositeFieldContainer[KVLength]
    def __init__(self, held: _Optional[_Iterable[_Union[KVLength, _Mapping]]] = ...) -> None: ...

class StatusRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class WorkerStatus(_message.Message):
    __slots__ = ("worker_id", "role", "address", "gpu_name", "state", "heartbeats", "lease_remaining_ms", "last_heartbeat_age_ms", "incarnation", "stats")
    class StatsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    WORKER_ID_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    ADDRESS_FIELD_NUMBER: _ClassVar[int]
    GPU_NAME_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    HEARTBEATS_FIELD_NUMBER: _ClassVar[int]
    LEASE_REMAINING_MS_FIELD_NUMBER: _ClassVar[int]
    LAST_HEARTBEAT_AGE_MS_FIELD_NUMBER: _ClassVar[int]
    INCARNATION_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    worker_id: str
    role: str
    address: str
    gpu_name: str
    state: str
    heartbeats: int
    lease_remaining_ms: int
    last_heartbeat_age_ms: int
    incarnation: int
    stats: _containers.ScalarMap[str, float]
    def __init__(self, worker_id: _Optional[str] = ..., role: _Optional[str] = ..., address: _Optional[str] = ..., gpu_name: _Optional[str] = ..., state: _Optional[str] = ..., heartbeats: _Optional[int] = ..., lease_remaining_ms: _Optional[int] = ..., last_heartbeat_age_ms: _Optional[int] = ..., incarnation: _Optional[int] = ..., stats: _Optional[_Mapping[str, float]] = ...) -> None: ...

class RecoveryEvent(_message.Message):
    __slots__ = ("epoch", "reason", "replaced", "detect_s", "reconfigure_s", "wait_s", "catch_up_s", "caught_up", "replayed_requests", "replayed_tokens", "replay_mismatches", "strategy", "kept_tokens", "checkpoint_query_s", "planned")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    REPLACED_FIELD_NUMBER: _ClassVar[int]
    DETECT_S_FIELD_NUMBER: _ClassVar[int]
    RECONFIGURE_S_FIELD_NUMBER: _ClassVar[int]
    WAIT_S_FIELD_NUMBER: _ClassVar[int]
    CATCH_UP_S_FIELD_NUMBER: _ClassVar[int]
    CAUGHT_UP_FIELD_NUMBER: _ClassVar[int]
    REPLAYED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    REPLAYED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    REPLAY_MISMATCHES_FIELD_NUMBER: _ClassVar[int]
    STRATEGY_FIELD_NUMBER: _ClassVar[int]
    KEPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_QUERY_S_FIELD_NUMBER: _ClassVar[int]
    PLANNED_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    reason: str
    replaced: _containers.RepeatedScalarFieldContainer[str]
    detect_s: float
    reconfigure_s: float
    wait_s: float
    catch_up_s: float
    caught_up: bool
    replayed_requests: int
    replayed_tokens: int
    replay_mismatches: int
    strategy: str
    kept_tokens: int
    checkpoint_query_s: float
    planned: bool
    def __init__(self, epoch: _Optional[int] = ..., reason: _Optional[str] = ..., replaced: _Optional[_Iterable[str]] = ..., detect_s: _Optional[float] = ..., reconfigure_s: _Optional[float] = ..., wait_s: _Optional[float] = ..., catch_up_s: _Optional[float] = ..., caught_up: bool = ..., replayed_requests: _Optional[int] = ..., replayed_tokens: _Optional[int] = ..., replay_mismatches: _Optional[int] = ..., strategy: _Optional[str] = ..., kept_tokens: _Optional[int] = ..., checkpoint_query_s: _Optional[float] = ..., planned: bool = ...) -> None: ...

class StatusReply(_message.Message):
    __slots__ = ("epoch", "workers", "pipeline", "recoveries", "counters", "standby", "strategy", "run_id", "recovering")
    class CountersEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: int
        def __init__(self, key: _Optional[str] = ..., value: _Optional[int] = ...) -> None: ...
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    WORKERS_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_FIELD_NUMBER: _ClassVar[int]
    RECOVERIES_FIELD_NUMBER: _ClassVar[int]
    COUNTERS_FIELD_NUMBER: _ClassVar[int]
    STANDBY_FIELD_NUMBER: _ClassVar[int]
    STRATEGY_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    RECOVERING_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    workers: _containers.RepeatedCompositeFieldContainer[WorkerStatus]
    pipeline: _containers.RepeatedScalarFieldContainer[str]
    recoveries: _containers.RepeatedCompositeFieldContainer[RecoveryEvent]
    counters: _containers.ScalarMap[str, int]
    standby: str
    strategy: str
    run_id: str
    recovering: bool
    def __init__(self, epoch: _Optional[int] = ..., workers: _Optional[_Iterable[_Union[WorkerStatus, _Mapping]]] = ..., pipeline: _Optional[_Iterable[str]] = ..., recoveries: _Optional[_Iterable[_Union[RecoveryEvent, _Mapping]]] = ..., counters: _Optional[_Mapping[str, int]] = ..., standby: _Optional[str] = ..., strategy: _Optional[str] = ..., run_id: _Optional[str] = ..., recovering: bool = ...) -> None: ...
