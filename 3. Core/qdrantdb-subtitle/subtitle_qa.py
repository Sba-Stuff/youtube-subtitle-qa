#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Subtitle QA - Qdrant Version
1. Create/Update Embeddings
2. Chat with your subtitles
"""

import argparse
import os
import re
from pathlib import Path
from typing import List
from uuid import uuid4

import numpy as np
from openai import OpenAI

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)


# ----------------------------------------------------------------------
# 1. SRT text extraction
# ----------------------------------------------------------------------
def parse_srt(file_path: str) -> str:
    """
    Extract plain text from an SRT file.
    Ignore index numbers and timestamps, keep only spoken lines.
    """

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()

    blocks = re.split(r"\n\s*\n", raw.strip())

    lines_out = []

    for block in blocks:
        block = block.strip()

        if not block:
            continue

        parts = block.split("\n")

        if len(parts) >= 3:
            text_lines = parts[2:]
        elif len(parts) == 2:
            text_lines = parts[1:]
        else:
            text_lines = parts

        clean = [
            re.sub(r"<[^>]+>", "", line).strip()
            for line in text_lines
        ]

        clean = [line for line in clean if line]

        lines_out.extend(clean)

    return " ".join(lines_out)


# ----------------------------------------------------------------------
# 2. Chunking
# ----------------------------------------------------------------------
def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> List[str]:

    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks = []
    current_chunk = ""

    for sent in sentences:

        if len(current_chunk) + len(sent) <= chunk_size:
            current_chunk += (" " + sent) if current_chunk else sent

        else:
            if current_chunk:
                chunks.append(current_chunk.strip())

            if overlap > 0 and current_chunk:
                overlap_text = current_chunk[-overlap:].lstrip()
                current_chunk = overlap_text + " " + sent
            else:
                current_chunk = sent

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# ----------------------------------------------------------------------
# 3. LM Studio Embedding Client
# ----------------------------------------------------------------------
class LMStudioEmbeddingClient:

    def __init__(
        self,
        api_base: str,
        model_name: str,
        timeout: int = 7200
    ):

        self.client = OpenAI(
            base_url=api_base,
            api_key="not-needed",
            timeout=timeout,
        )

        self.model_name = model_name

    def embed(self, texts: List[str]) -> List[List[float]]:

        response = self.client.embeddings.create(
            model=self.model_name,
            input=texts,
        )

        return [item.embedding for item in response.data]


# ----------------------------------------------------------------------
# 4. Model Selection
# ----------------------------------------------------------------------
def get_lm_studio_models(api_base: str, timeout: int = 7200):

    client = OpenAI(
        base_url=api_base,
        api_key="not-needed",
        timeout=timeout,
    )

    models = client.models.list()

    embed_models = []
    chat_models = []

    for m in models.data:

        mid = m.id

        if "embed" in mid.lower():
            embed_models.append(mid)
        else:
            chat_models.append(mid)

    return {
        "embed": embed_models,
        "chat": chat_models,
    }


def select_model(models: list, category: str):

    if not models:
        print(f"No {category} models found.")
        exit(1)

    if len(models) == 1:
        print(f"Using {category} model: {models[0]}")
        return models[0]

    print(f"\nAvailable {category} models:")

    for i, m in enumerate(models, 1):
        print(f"{i}. {m}")

    choice = input(f"Choose {category} model: ").strip()

    try:
        idx = int(choice) - 1
        return models[idx]
    except:
        return models[0]


# ----------------------------------------------------------------------
# 5. Create Embeddings
# ----------------------------------------------------------------------
def create_embeddings(args):

    print("\n" + "=" * 60)
    print("EMBEDDING CREATION MODE")
    print("=" * 60)

    available = get_lm_studio_models(
        args.api_base,
        args.timeout,
    )

    if not available["embed"]:
        print("No embedding models loaded in LM Studio.")
        return

    embed_model = select_model(
        available["embed"],
        "embedding",
    )

    embedder = LMStudioEmbeddingClient(
        args.api_base,
        embed_model,
        args.timeout,
    )

    srt_files = list(Path(args.folder).glob("*.srt"))

    if not srt_files:
        print("No SRT files found.")
        return

    print(f"\nFound {len(srt_files)} subtitle files.")

    # ------------------------------------------------------------
    # QDRANT
    # ------------------------------------------------------------
    qdrant = QdrantClient(path=args.db)

    collection_name = "subtitles"

    existing = [c.name for c in qdrant.get_collections().collections]

    if collection_name in existing:

        response = input(
            "\nClear existing collection? (y/n): "
        ).strip().lower()

        if response == "y":
            qdrant.delete_collection(collection_name)

    existing = [c.name for c in qdrant.get_collections().collections]

    if collection_name not in existing:

        # Create temporary embedding to detect dimensions
        test_embedding = embedder.embed(["test"])[0]

        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=len(test_embedding),
                distance=Distance.COSINE,
            ),
        )

        print(f"Created collection: {collection_name}")

    total_chunks = 0

    BATCH_SIZE = 64

    for file_idx, srt_path in enumerate(srt_files, 1):

        file_name = srt_path.name

        print(
            f"\n[{file_idx}/{len(srt_files)}] Processing {file_name}"
        )

        try:

            text = parse_srt(str(srt_path))

            chunks = chunk_text(
                text,
                args.chunk_size,
                args.chunk_overlap,
            )

            if not chunks:
                continue

            # ----------------------------------------------------
            # Batch embedding generation
            # ----------------------------------------------------
            for i in range(0, len(chunks), BATCH_SIZE):

                batch_chunks = chunks[i:i + BATCH_SIZE]

                embeddings = embedder.embed(batch_chunks)

                points = []

                for chunk, embedding in zip(
                    batch_chunks,
                    embeddings
                ):

                    points.append(
                        PointStruct(
                            id=str(uuid4()),
                            vector=embedding,
                            payload={
                                "source": file_name,
                                "text": chunk,
                            },
                        )
                    )

                qdrant.upsert(
                    collection_name=collection_name,
                    points=points,
                )

            total_chunks += len(chunks)

            print(f"Added {len(chunks)} chunks.")

        except Exception as e:
            print(f"ERROR: {e}")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Total chunks indexed: {total_chunks}")


# ----------------------------------------------------------------------
# 6. Chat
# ----------------------------------------------------------------------
def chat_with_subtitles(args):

    print("\n" + "=" * 60)
    print("CHAT MODE")
    print("=" * 60)

    available = get_lm_studio_models(
        args.api_base,
        args.timeout,
    )

    if not available["embed"]:
        print("No embedding models loaded.")
        return

    if not available["chat"]:
        print("No chat models loaded.")
        return

    embed_model = select_model(
        available["embed"],
        "embedding",
    )

    chat_model = select_model(
        available["chat"],
        "chat",
    )

    embedder = LMStudioEmbeddingClient(
        args.api_base,
        embed_model,
        args.timeout,
    )

    client = OpenAI(
        base_url=args.api_base,
        api_key="not-needed",
        timeout=args.timeout,
    )

    qdrant = QdrantClient(path=args.db)

    print("\nReady!")
    print("Type 'exit' to quit.")

    while True:

        query = input("\nQuestion: ").strip()

        if not query:
            continue

        if query.lower() in ["exit", "quit"]:
            break

        try:

            query_embedding = embedder.embed([query])[0]

            results = qdrant.query_points(
    collection_name="subtitles",
    query=query_embedding,
    limit=args.top_k,
    #with_payload=True,
    with_vectors=False
)

            if not results:
                print("No relevant info found.")
                continue

            context_parts = []

            sources = []

            for idx, hit in enumerate(results.points, 1):

                payload = hit.payload

                text = payload["text"]

                source = payload["source"]

                sources.append(source)

                context_parts.append(
                    f"[{idx}] Source: {source}\n{text}"
                )

            context = "\n\n".join(context_parts)

            system_prompt = (
                "You are a helpful assistant.\n"
                "Use ONLY the provided context.\n"
                "Reference source numbers like [1], [2].\n\n"
                "CONTEXT:\n"
                f"{context}"
            )

            messages = [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": query,
                },
            ]

            print("\nThinking...")

            response = client.chat.completions.create(
                model=chat_model,
                messages=messages,
                temperature=0.7,
            )

            answer = response.choices[0].message.content

            print("\n" + "=" * 60)
            print("ANSWER")
            print("=" * 60)

            print(answer)

            print("\n" + "-" * 60)
            print("SOURCES")
            print("-" * 60)

            for src in sorted(set(sources)):
                print(f"- {src}")

        except Exception as e:
            print(f"ERROR: {e}")


# ----------------------------------------------------------------------
# 7. Menu
# ----------------------------------------------------------------------
def display_menu():

    print("\n" + "=" * 60)
    print("SUBTITLE QA SYSTEM (QDRANT)")
    print("=" * 60)
    print("1. Create/Update Embeddings")
    print("2. Chat with Subtitles")
    print("3. Exit")
    print("=" * 60)


# ----------------------------------------------------------------------
# 8. Main
# ----------------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--folder",
        required=True,
        help="Folder containing .srt files",
    )

    parser.add_argument(
        "--db",
        default="./qdrant_data",
        help="Qdrant database path",
    )

    parser.add_argument(
        "--api-base",
        default="http://localhost:1234/v1",
        help="LM Studio API URL",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
    )
    #default=5

    parser.add_argument(
        "--timeout",
        type=int,
        default=7200,
    )

    args = parser.parse_args()

    if not os.path.exists(args.folder):
        print(f"Folder does not exist: {args.folder}")
        return

    while True:

        display_menu()

        choice = input("\nSelect option: ").strip()

        if choice == "1":
            create_embeddings(args)

        elif choice == "2":
            chat_with_subtitles(args)

        elif choice == "3":
            break

        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()