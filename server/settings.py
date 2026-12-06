"""Server settings (environment variables prefixed ``GODSPEED_``)."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path


@dataclasses.dataclass
class Settings:
    data_dir: Path = Path("data/godspeed")
    max_worlds: int = 32
    stream_ring: int = 1024
    client_queue: int = 64
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    # trained-policy checkpoints: policy="checkpoint:<name>" resolves through this registry
    policy_config: Path = Path("configs/game/policies.yaml")
    policy_checkpoints: Path = Path("benchmarks/learning/results/exp1/checkpoints")

    @staticmethod
    def from_env() -> Settings:
        env = os.environ.get
        return Settings(
            data_dir=Path(env("GODSPEED_DATA_DIR", "data/godspeed")),
            max_worlds=int(env("GODSPEED_MAX_WORLDS", "32")),
            stream_ring=int(env("GODSPEED_STREAM_RING", "1024")),
            client_queue=int(env("GODSPEED_CLIENT_QUEUE", "64")),
            cors_origins=tuple(
                o for o in env("GODSPEED_CORS_ORIGINS",
                               "http://localhost:5173,http://127.0.0.1:5173").split(",") if o
            ),
            policy_config=Path(env("GODSPEED_POLICY_CONFIG", "configs/game/policies.yaml")),
            policy_checkpoints=Path(env(
                "GODSPEED_POLICY_CHECKPOINTS",
                "benchmarks/learning/results/exp1/checkpoints")),
        )
