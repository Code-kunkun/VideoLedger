"""Compatibility imports from the shared evaluation package."""

from videoledger.benchmarks import (
    load_videomme,
    load_videoodyssey,
    load_lvbench,
    load_longvideobench,
    load_benchmark,
    load_egolife,
    load_egor1bench,
    load_egomemreason,
    load_mmlifelong,
    load_scalelong,
    load_m3benchrobot,
    load_benchmark_all,
    BENCHMARK_LOADERS,
    BENCHMARK_LOADERS_ALL,
)

__all__ = [
    "BENCHMARK_LOADERS", "BENCHMARK_LOADERS_ALL", "load_benchmark", "load_benchmark_all",
    "load_egolife", "load_egomemreason", "load_egor1bench", "load_longvideobench",
    "load_lvbench", "load_m3benchrobot", "load_mmlifelong", "load_scalelong", "load_videomme",
    "load_videoodyssey",
]
