"""Explicit pipeline entry; original PPO math and checkpoint protocol unchanged."""
from . import estimated, horizon
from .pipelined import PipelinedNativePool


def main():
    estimated.EstimatedNativePool = PipelinedNativePool
    horizon.main()


if __name__ == '__main__':
    main()
