"""The shared corpus and the labelled question set.

`corpus.json` is the course's own Module 0 and Module 1 lessons, split into chunks of at
most 800 characters (150 characters of overlap) when the course site builds. The playground
on the site and every exercise here search the same chunks, so results are comparable.
`questions.json` lists questions with the ids of the chunks that answer them; the last one
is deliberately unanswerable (no expected chunks).
"""

import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent


@dataclass(frozen=True)
class Chunk:
    id: str
    lesson: str
    lesson_title: str
    heading: str
    text: str

    @property
    def section(self) -> str:
        """Lesson plus heading, the id without its trailing chunk number."""
        return self.id.rsplit("--", 1)[0]


@dataclass(frozen=True)
class Question:
    question: str
    expected_chunk_ids: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.expected_chunk_ids)


def load_corpus() -> list[Chunk]:
    raw = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    return [Chunk(c["id"], c["lesson"], c["lessonTitle"], c["heading"], c["text"]) for c in raw]


def load_questions() -> list[Question]:
    raw = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    return [Question(q["question"], tuple(q["expectedChunkIds"])) for q in raw]
