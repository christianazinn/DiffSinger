from __future__ import annotations

from utils.hparams import hparams


def _normalize_prefix(prefix: str) -> str:
    if prefix == 'val':
        return 'valid'
    return prefix


def static_batching_enabled() -> bool:
    cfg = hparams.get('static_batching') or {}
    return bool(cfg.get('enabled', False))


def get_static_batching_buckets() -> list[dict]:
    if not static_batching_enabled():
        return []

    cfg = hparams.get('static_batching') or {}
    buckets = cfg.get('buckets', [])
    if not isinstance(buckets, list) or len(buckets) == 0:
        raise ValueError('static_batching.enabled is true, but static_batching.buckets is empty.')

    normalized = []
    for bucket_id, bucket in enumerate(buckets):
        if not isinstance(bucket, dict):
            raise TypeError(f'Invalid static batching bucket at index {bucket_id}: {bucket!r}')

        max_frames = int(bucket['max_frames'])
        max_tokens = int(bucket['max_tokens'])
        batch_size = int(bucket['batch_size'])
        val_batch_size = int(bucket.get('val_batch_size', batch_size))
        if max_frames <= 0 or max_tokens <= 0:
            raise ValueError(f'Invalid static batching bucket {bucket_id}: lengths must be positive.')
        if batch_size <= 0 or val_batch_size <= 0:
            raise ValueError(f'Invalid static batching bucket {bucket_id}: batch sizes must be positive.')

        normalized.append({
            'bucket_id': bucket_id,
            'max_frames': max_frames,
            'max_tokens': max_tokens,
            'batch_size': batch_size,
            'val_batch_size': val_batch_size,
        })

    return normalized


def resolve_static_batch_bucket(num_frames: int, num_tokens: int) -> tuple[int, dict]:
    for bucket_id, bucket in enumerate(get_static_batching_buckets()):
        if num_frames <= bucket['max_frames'] and num_tokens <= bucket['max_tokens']:
            return bucket_id, bucket
    raise ValueError(
        'Sample does not fit any static batching bucket: '
        f'frames={num_frames}, tokens={num_tokens}.'
    )


def get_static_batch_size(bucket_id: int, prefix: str) -> int:
    prefix = _normalize_prefix(prefix)
    bucket = get_static_batching_buckets()[bucket_id]
    if prefix == 'train':
        return bucket['batch_size']
    if prefix == 'valid':
        return bucket['val_batch_size']
    raise ValueError(f'Unsupported dataset prefix for static batching: {prefix}')


def static_batching_drop_last(prefix: str) -> bool:
    prefix = _normalize_prefix(prefix)
    cfg = hparams.get('static_batching') or {}
    prefix_cfg = cfg.get(prefix) or {}
    if not isinstance(prefix_cfg, dict):
        raise TypeError(f'Invalid static_batching.{prefix} config: {prefix_cfg!r}')
    if 'drop_last' in prefix_cfg:
        return bool(prefix_cfg['drop_last'])
    return prefix == 'train'
