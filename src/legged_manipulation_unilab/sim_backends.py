"""Canonical backend names at the SharedWM configuration boundary."""

SIM_BACKENDS = ("mujoco", "mjwarp", "motrix", "mtxwarp")
CUDA_BACKENDS = frozenset({"mjwarp", "mtxwarp"})
DEVICE_BACKENDS = frozenset({"mjwarp", "motrix_gpu"})


def canonical_backend(name):
    return "motrix" if name == "motrixsim" else name
