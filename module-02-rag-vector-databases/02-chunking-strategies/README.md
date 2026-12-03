# 02 · Chunking strategies

Rebuild each lesson section from the shipped chunks, re-chunk it at 300, 800, and 1500 characters (sentence-aware, 20% overlap, never across sections), embed every version, and compare how often retrieval finds the right section. Lesson: *Chunking strategies*.

```bash
uv run module-02-rag-vector-databases/02-chunking-strategies/chunking.py
SIZES=200,500,1000 uv run module-02-rag-vector-databases/02-chunking-strategies/chunking.py
```

**Output shape:** one row per size with the chunk count, the average chunk length, the section-level hit@5 over the 18 answerable questions, and the indexing time.

**How it is scored:** the labels in `questions.json` name chunk ids of the default 800-character chunking. A 300-character chunking has different chunks and ids, so a retrieved chunk counts as a hit when it comes from the same section (lesson + heading) as an expected chunk. The same rule applies to every size, including 800, which is why its numbers differ slightly from the chunk-level numbers in lessons 4 and 6.

**What to notice:**

- 800 reproduces the shipped corpus (79 chunks); 1500 gives exactly one chunk per section, because chunks never cross a heading.
- Smaller chunks triple the count and can split one idea in two; larger ones carry more text into the prompt for every hit. A difference of one question out of 18 is noise, not a winner.

**Try next:** chunk across headings (one chunk per lesson) and see what happens to the hit rate and to the prompt size.
