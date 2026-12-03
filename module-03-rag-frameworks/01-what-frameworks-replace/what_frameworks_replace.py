"""What a framework replaces, and what it hides: Module 2's pipeline mapped onto LangChain and LlamaIndex.

Run (no Ollama, no Docker):  uv run module-03-rag-frameworks/01-what-frameworks-replace/what_frameworks_replace.py

Nothing here calls a model. The script imports the framework classes that replace each by-hand step,
then inspects three things those classes decide for you: the text that reaches the embedder, the
prompt that reaches the model, and the packages that reach your lock file.
"""

import importlib
import sys
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Module 3's bootstrap
import bootstrap  # noqa: E402  puts Module 2's `rag` package on the import path

from llama_index.core.query_engine.citation_query_engine import CITATION_QA_TEMPLATE  # noqa: E402
from llama_index.core.schema import MetadataMode, TextNode  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from packaging.requirements import Requirement  # noqa: E402
from packaging.utils import canonicalize_name  # noqa: E402

from rag.data import load_corpus  # noqa: E402
from rag.pipeline import INSTRUCTIONS, NOT_IN_SOURCES  # noqa: E402

# Each by-hand step from Module 2, and the class that replaces it in each framework.
# Every entry is "module:attribute" and is imported below, so the table fails loudly if an API moves.
# "chunking" is Module 2's chunking exercise, loaded from its folder through the bootstrap.
MAPPING = [
    ("A chunk with metadata", "rag.data:Chunk",
     "langchain_core.documents:Document", "llama_index.core.schema:TextNode"),
    ("Split text into chunks", "chunking:chunk_text",
     "langchain_text_splitters:RecursiveCharacterTextSplitter", "llama_index.core.node_parser:SentenceSplitter"),
    ("Embed text", "rag.embeddings:embed",
     "langchain_ollama:OllamaEmbeddings", "llama_index.embeddings.ollama:OllamaEmbedding"),
    ("Store vectors", "rag.adapters.chroma_store:ChromaStore",
     "langchain_chroma:Chroma", "llama_index.vector_stores.chroma:ChromaVectorStore"),
    ("Retrieve the top k", "rag.pipeline:retrieve",
     "langchain_core.vectorstores:VectorStoreRetriever", "llama_index.core.retrievers:VectorIndexRetriever"),
    ("Build the prompt", "rag.pipeline:build_messages",
     "langchain_core.prompts:ChatPromptTemplate", "llama_index.core.prompts:PromptTemplate"),
    ("Generate the answer", "rag.pipeline:generate",
     "langchain_ollama:ChatOllama", "llama_index.llms.ollama:Ollama"),
    ("Retrieve, then answer with citations", "rag.pipeline:answer",
     "langchain_core.runnables:RunnableSequence", "llama_index.core.query_engine:CitationQueryEngine"),
]

# What each stack adds on top of the by-hand pipeline's own dependencies.
BY_HAND = ["chromadb", "litellm", "python-dotenv"]
STACKS = {
    "LangChain": ["langchain", "langchain-chroma", "langchain-ollama", "langchain-text-splitters"],
    "LlamaIndex": ["llama-index-core", "llama-index-embeddings-ollama", "llama-index-llms-ollama",
                   "llama-index-vector-stores-chroma"],
}


def resolve(path: str) -> str:
    module_name, attribute = path.split(":")
    module = bootstrap.load_module2_chunking() if module_name == "chunking" else importlib.import_module(module_name)
    getattr(module, attribute)  # raises if the API moved
    return attribute


def installed_closure(roots: list[str]) -> set[str]:
    """Installed distributions reachable from `roots` through their requirements (extras not included)."""
    seen: set[str] = set()
    pending = [canonicalize_name(root) for root in roots]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        try:
            requirements = requires(name) or []
        except PackageNotFoundError:
            continue  # declared but not installed on this platform
        seen.add(name)
        for line in requirements:
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(canonicalize_name(requirement.name))
    return seen


def main() -> int:
    try:
        rows = [(step, resolve(by_hand), resolve(lc), resolve(li)) for step, by_hand, lc, li in MAPPING]
    except (ImportError, AttributeError) as error:  # Shown as-is: a moved API is exactly the churn the lesson is about.
        print(f"A mapped class no longer imports: {error}", file=sys.stderr)
        return 1

    print("1. The same pipeline, three ways (every name below was imported just now)\n")
    widths = [max(len(row[i]) for row in rows + [("Step", "By hand (Module 2)", "LangChain", "LlamaIndex")])
              for i in range(4)]
    for row in [("Step", "By hand (Module 2)", "LangChain", "LlamaIndex")] + rows:
        print("   " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())

    chunk = load_corpus()[0]
    metadata = {"lesson_title": chunk.lesson_title, "heading": chunk.heading}
    document = Document(page_content=chunk.text, metadata=metadata)
    node = TextNode(text=chunk.text, metadata=metadata)
    embedded = node.get_content(MetadataMode.EMBED)
    print(f"\n2. The text that reaches the embedder, for chunk {chunk.id}")
    print(f"   By hand:    {len(chunk.text)} characters, the chunk text only")
    print(f"   LangChain:  {len(document.page_content)} characters, page_content only; metadata is not embedded")
    print(f"   LlamaIndex: {len(embedded)} characters by default; it prepends the metadata:")
    for line in embedded.splitlines()[:3]:
        print(f"      | {line}")
    fixed = TextNode(text=chunk.text, metadata=metadata, excluded_embed_metadata_keys=list(metadata))
    print(f"   With excluded_embed_metadata_keys set: {len(fixed.get_content(MetadataMode.EMBED))} characters, "
          "the same text as by hand")

    template = CITATION_QA_TEMPLATE.get_template()
    fixed_text = template.replace("{context_str}", "").replace("{query_str}", "")
    print("\n3. The instructions that reach the model, without the sources and the question")
    print(f"   By hand:    {len(INSTRUCTIONS)} characters after the sources, written by you; "
          f"no answer comes back as {NOT_IN_SOURCES}")
    print("   LangChain:  none; the pinned packages ship no RAG prompt, so you write a ChatPromptTemplate")
    print(f"   LlamaIndex: {len(fixed_text)} characters before the sources, with a worked example, "
          "from CitationQueryEngine's default. It opens with:")
    print(f"      | {template.splitlines()[0][:96]}...")

    base = installed_closure(BY_HAND)
    print("\n4. The packages that reach your lock file")
    print(f"   By hand:    {len(base)} installed distributions (chromadb, litellm, python-dotenv, and what they pull in)")
    for stack, roots in STACKS.items():
        added = installed_closure(roots) - base
        pinned = ", ".join(f"{root}=={version(root)}" for root in roots)
        print(f"   {stack + ':':<11} +{len(added)} more on top of that ({pinned})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
