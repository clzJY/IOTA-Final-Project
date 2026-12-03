"""Same SMDP-PPO with explicitly owned, optionally colocated frozen replicas."""
from . import estimated, horizon
from .per_gpu import PerGpuNativePool
from .replicated import serving


def main():
    horizon.serving = serving
    estimated.EstimatedNativePool = PerGpuNativePool
    horizon.main()


if __name__ == '__main__':
    main()
