from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    seed: int = 42
    users: int = 6000
    min_events: int = 15
    min_likes: int = 5
    min_support: int = 4
    catalog: int = 8000
    anchors: int = 16
    graph_degree: int = 40
    damping: float = 0.75
    ppr_steps: int = 6
    graph_k: int = 70
    text_k: int = 35
    dim: int = 64
    folds: int = 3
    label_quantile: float = 0.70
    drop_fraction: float = 0.40
    budget: int = 100
    trees: int = 100
    threads: int = 2

