"""Explicit independent-replica collector entry with unchanged SMDP-PPO."""
import os
from . import estimated, horizon
from .pipelined import PipelinedNativePool
from .per_gpu import PerGpuNativePool


def main():
    kind = os.environ['IOTA_COLLECTOR_KIND']
    if kind not in ['pipeline', 'per_gpu']:
        raise ValueError('verified collector kind')
    estimated.EstimatedNativePool = PerGpuNativePool if kind == 'per_gpu' else PipelinedNativePool
    horizon.main()


if __name__ == '__main__':
    main()
