"""Grounded answers with citations: inline [n] markers, then a structured-output variant.

Run (Ollama, free):      uv run module-02-rag-vector-databases/05-grounded-answers/grounded_answers.py
Hosted model, own key:   MODEL=openai/gpt-4.1-mini EMBED_MODEL=openai/text-embedding-3-small uv run ...

No Docker: retrieval uses Chroma inside this process.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the shared `rag` package

from litellm import completion
from pydantic import BaseModel, ValidationError, ValidationInfo, field_validator

from rag.adapters.chroma_store import ChromaStore
from rag.data import load_corpus, load_questions
from rag.pipeline import MODEL, NOT_IN_SOURCES, build_messages, cited_numbers, generate, index, model_extra, retrieve

K = 4
QUESTIONS = [q.question for q in load_questions()][:2] + [load_questions()[-1].question]  # the last is unanswerable


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[int]

    @field_validator("citations")
    @classmethod
    def citations_exist(cls, citations: list[int], info: ValidationInfo) -> list[int]:
        # The number of sources is only known at call time, so it arrives through the validation context.
        k = (info.context or {}).get("k", 0)
        missing = [n for n in citations if not 1 <= n <= k]
        if missing:
            raise ValueError(f"cites sources {missing}, but only [1]..[{k}] were given")
        return citations


STRUCTURED_INSTRUCTIONS = (
    "Answer the question in one to three sentences using only the sources above. "
    "Put the numbers of the sources you used in `citations`. "
    f"If no source answers the question, set `answer` to {NOT_IN_SOURCES} and `citations` to []."
)


def structured_answer(question: str, chunks) -> tuple[str, GroundedAnswer | str]:
    response = completion(
        model=MODEL,
        messages=build_messages(question, chunks, STRUCTURED_INSTRUCTIONS),
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "grounded_answer", "schema": GroundedAnswer.model_json_schema()},
        },
        temperature=0,
        **model_extra(MODEL),
    )
    raw = response.choices[0].message.content or ""
    try:
        return raw, GroundedAnswer.model_validate_json(raw, context={"k": len(chunks)})
    except ValidationError as error:
        return raw, f"invalid: {error.errors()[0]['msg']}"


def check_inline(answer: str, k: int) -> str:
    if NOT_IN_SOURCES in answer:
        return "refused (NOT_IN_SOURCES)" + (" mixed with an answer" if answer.strip() != NOT_IN_SOURCES else "")
    cited = cited_numbers(answer)
    if not cited:
        return "no citations"
    bad = [n for n in cited if not 1 <= n <= k]
    return f"cites {cited}" + (f", but {bad} do not exist" if bad else ", all exist")


def main() -> int:
    try:
        store = ChromaStore()
        index(store, load_corpus())
        for question in QUESTIONS:
            chunks = [chunk for chunk, _ in retrieve(store, question, K)]
            print(f"Q: {question}")
            for n, chunk in enumerate(chunks, start=1):
                print(f"   [{n}] {chunk.lesson_title} > {chunk.heading}")

            inline = generate(question, chunks)
            print(f"  Inline markers: {inline}")
            print(f"    check: {check_inline(inline, K)}")

            raw, parsed = structured_answer(question, chunks)
            print(f"  Structured:     {raw}")
            print(f"    check: {parsed if isinstance(parsed, str) else f'valid, cites {parsed.citations}'}")
            print()
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request failed: {error}", file=sys.stderr)
        return 1
    print("A valid citation number only proves the format. Whether the cited source supports the")
    print("claim is faithfulness, which lesson 6 measures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
