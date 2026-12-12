"""Run the demo brief with a checkpointer until one judge call hangs, for a SIGKILL test.

Usage: python tests/crash_run.py DB MARKER. The other three judges answer; the last one
waits briefly so their results are saved, touches MARKER, and then hangs until the parent
kills the process.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from panel.config import DEMO_TASK, Settings
from panel.graph import Pipeline
from panel.llm import FakeModel, ModelCall, ModelReply
from panel.persist import open_checkpointer
from panel.retrieval import EvidenceIndex

ROOT = Path(__file__).resolve().parent.parent
LAST = "dataclasses-use-annotations"


class Hang(FakeModel):
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    async def complete[T](self, call: ModelCall[T]) -> ModelReply[T]:  # type: ignore[type-var]
        if call.role == "judge" and call.key == LAST:
            await asyncio.sleep(0.5)
            self.marker.touch()
            await asyncio.sleep(3600)
        return await super().complete(call)  # type: ignore[type-var]


async def main(db: Path, marker: Path) -> None:
    settings = Settings(_env_file=None, provider="fake", call_timeout_s=3600)  # type: ignore[call-arg]
    index = EvidenceIndex.from_directory(ROOT / "data" / "corpus")
    async with open_checkpointer(db) as saver:
        await Pipeline(Hang(marker), index, settings, saver).run(DEMO_TASK, "r1")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2])))
