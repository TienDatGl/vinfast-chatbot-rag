# utils_upsert.py
from __future__ import annotations
import json, time
from pathlib import Path
from typing import Iterable, Optional, Sequence

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from langchain.schema import Document

from app.config import settings


def _build_embeddings(embedding_model: Optional[str] = None):
    name = embedding_model or settings.default_embedding_model
    conf = settings.embedding_models.get(name, settings.embedding_models[settings.default_embedding_model])
    emb = HuggingFaceEmbeddings(
        model_name=conf["name"],
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return emb, conf["dimension"]


def _iter_jsonl_docs(paths: Sequence[Path]) -> Iterable[Document]:
    """Đọc nhiều file JSONL và yield từng Document với metadata tối thiểu."""
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                text = rec.get("text")
                if not text:
                    continue
                meta = {k: rec.get(k) for k in ("model", "doc_type", "section", "url", "crawl_date") if k in rec}
                yield Document(page_content=text, metadata=meta)


def upsert_writer_outputs_to_pinecone(
    model: str,
    *,
    base_out_dir: Optional[str] = None,
    index_name: Optional[str] = None,
    namespace: Optional[str] = None,
    embedding_model: Optional[str] = None,
    batch_size: int = 128,
) -> int:
    """
    Upsert writer outputs (article/spec JSONL) vào Pinecone.

    Args:
        model: tên model, vd 'vf6'
        base_out_dir: gốc OUT_DIR (mặc định lấy từ settings.OUT_DIR)
        index_name: tên index pinecone (mặc định settings.pinecone_index_name)
        namespace: namespace trong pinecone (mặc định "all" để hỗ trợ query cross-model)
        embedding_model: key của embedding trong settings.embedding_models
        batch_size: số doc mỗi lần add

    Returns:
        Tổng số docs đã upsert.
    """
    FILE_DIR = Path(__file__).resolve().parent
    DEFAULT_OUT_DIR = str(FILE_DIR / "out")
    raw_out = base_out_dir or getattr(settings, "OUT_DIR", DEFAULT_OUT_DIR)
    # normalize to absolute path; if relative, resolve against this file's directory
    out_path = Path(raw_out)
    if not out_path.is_absolute():
        out_path = (FILE_DIR / raw_out).resolve()
    base_out_dir = str(out_path)
    index_name = index_name or settings.pinecone_index_name

    # default namespace: use a shared "all" for cross-model queries
    if namespace is None:
        namespace = "all"

    # 1) build paths
    out_dir = Path(base_out_dir) / model
    chunks = out_dir / f"{model}-chunks.jsonl"
    specs = out_dir / f"{model}-specs.jsonl"
    paths = [chunks, specs]

    # 2) collect docs (generator)
    docs_iter = list(_iter_jsonl_docs(paths))
    if not docs_iter:
        # không có gì để upsert
        return 0

    # enforce/override model metadata so downstream filters always work
    for d in docs_iter:
        if d.metadata is None:
            d.metadata = {}
        d.metadata["model"] = model

    # 3) init pinecone + index
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    emb, dim = _build_embeddings(embedding_model)

    existing = pc.list_indexes().names()
    if index_name in existing:
        desc = pc.describe_index(index_name)
        if desc.dimension != dim:
            raise ValueError(
                f"Index '{index_name}' has dim={desc.dimension}, embeddings dim={dim}. "
                f"Please recreate index or switch embedding model."
            )
    else:
        pc.create_index(
            name=index_name,
            dimension=dim,
            metric=settings.pinecone_metric,
            spec=ServerlessSpec(cloud="aws", region=settings.pinecone_region),
        )
        time.sleep(20)

    # 4) vector store + upsert (chunked)
    vs = PineconeVectorStore.from_existing_index(index_name=index_name, embedding=emb, namespace=namespace)

    total = 0
    for i in range(0, len(docs_iter), batch_size):
        batch = docs_iter[i : i + batch_size]
        vs.add_documents(batch)
        total += len(batch)

    return total


# New function: upsert_all_models_to_pinecone
def upsert_all_models_to_pinecone(
    *,
    base_out_dir: Optional[str] = None,
    index_name: Optional[str] = None,
    namespace: Optional[str] = None,
    embedding_model: Optional[str] = None,
    batch_size: int = 128,
) -> dict[str, int]:
    """
    Upsert tất cả các model (các thư mục con) trong OUT_DIR vào Pinecone.

    Returns:
        dict: {model_name: số_docs_upserted}
    """
    FILE_DIR = Path(__file__).resolve().parent
    DEFAULT_OUT_DIR = str(FILE_DIR / "out")
    raw_out = base_out_dir or getattr(settings, "OUT_DIR", DEFAULT_OUT_DIR)
    base = Path(raw_out)
    if not base.is_absolute():
        base = (FILE_DIR / raw_out).resolve()
    base_out_dir = str(base)
    results: dict[str, int] = {}

    base_path = Path(base_out_dir)
    if not base_path.exists():
        print(f"[upsert_all] OUT_DIR not found: {base_path}")
        return results

    for subdir in base_path.iterdir():
        if not subdir.is_dir():
            continue
        model_name = subdir.name
        try:
            count = upsert_writer_outputs_to_pinecone(
                model=model_name,
                base_out_dir=base_out_dir,
                index_name=index_name,
                namespace=namespace,
                embedding_model=embedding_model,
                batch_size=batch_size,
            )
            results[model_name] = count
            print(f"[{model_name}] Upserted {count} docs")
        except Exception as e:
            # vẫn tiếp tục những model khác
            print(f"[{model_name}] Error: {e}")
            results[model_name] = 0
    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1].lower() == "all":
        summary = upsert_all_models_to_pinecone()
        print("Summary:", summary)
    else:
        model = sys.argv[1] if len(sys.argv) > 1 else "vf6"
        total = upsert_writer_outputs_to_pinecone(model)
        print(f"Upserted {total} docs for model={model}")