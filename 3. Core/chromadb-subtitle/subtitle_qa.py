#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Subtitle QA - Menu-based system with LM Studio
1. Create/Update Embeddings
2. Chat with your subtitles
"""

import argparse
import os
import re
from pathlib import Path
from typing import List

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI


# ----------------------------------------------------------------------
# 1. SRT text extraction
# ----------------------------------------------------------------------
def parse_srt(file_path: str) -> str:
    """
    Extract plain text from an SRT file.
    Ignore index numbers and timestamps, keep only the spoken lines.
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()

    # Split into subtitle blocks (one blank line separates them)
    blocks = re.split(r"\n\s*\n", raw.strip())
    lines_out = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        parts = block.split("\n")
        # First line is the index (optional), second the timestamp,
        # everything else is text.
        if len(parts) >= 3:
            # drop index and timestamp lines
            text_lines = parts[2:]
        elif len(parts) == 2:
            # maybe missing an index line - timestamp line is first
            text_lines = parts[1:]
        else:
            # only one line in block - just take it
            text_lines = parts
        # Remove common HTML tags like <i>, </i> if present
        clean = [re.sub(r"<[^>]+>", "", line).strip() for line in text_lines]
        clean = [line for line in clean if line]
        lines_out.extend(clean)

    return " ".join(lines_out)


# ----------------------------------------------------------------------
# 2. Simple text chunker (no external dependencies)
# ----------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Split text into chunks of roughly `chunk_size` characters,
    with `overlap` characters overlap between consecutive chunks.
    """
    # Split on sentence boundaries to keep chunks meaningful
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk = ""
    for sent in sentences:
        if len(current_chunk) + len(sent) <= chunk_size:
            current_chunk += (" " + sent) if current_chunk else sent
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # start a new chunk with overlap
            if overlap > 0 and current_chunk:
                # take last `overlap` characters as start for the next chunk
                overlap_text = current_chunk[-overlap:].lstrip()
                current_chunk = overlap_text + " " + sent
            else:
                current_chunk = sent
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks


# ----------------------------------------------------------------------
# 3. Custom LM Studio embedding function for Chroma
# ----------------------------------------------------------------------
class LMStudioEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """
    Call LM Studio's /v1/embeddings endpoint using the given model name.
    """
    def __init__(self, api_base: str, model_name: str, timeout: int = 7200):
        self.client = OpenAI(
            base_url=api_base, 
            api_key="not-needed",
            timeout=timeout
        )
        self.model_name = model_name
        self.timeout = timeout

    def __call__(self, texts: List[str]) -> List[List[float]]:
        # LM Studio's embedding endpoint may have a max batch size.
        # We'll send all texts in one request; if you hit limits, split into batches.
        response = self.client.embeddings.create(
            model=self.model_name,
            input=texts,
        )
        return [item.embedding for item in response.data]


# ----------------------------------------------------------------------
# 4. LM Studio model selection helper
# ----------------------------------------------------------------------
def get_lm_studio_models(api_base: str, timeout: int = 7200) -> dict:
    """
    Return a dict with keys 'embed' and 'chat' listing loaded model IDs.
    """
    client = OpenAI(base_url=api_base, api_key="not-needed", timeout=timeout)
    models = client.models.list()
    embed_models = []
    chat_models = []
    for m in models.data:
        mid = m.id
        if "embed" in mid.lower():
            embed_models.append(mid)
        else:
            chat_models.append(mid)
    return {"embed": embed_models, "chat": chat_models}


def select_model(models: list, category: str) -> str:
    """Prompt the user to pick a model from a list."""
    if not models:
        print(f"No {category} model found. Make sure one is loaded in LM Studio.")
        exit(1)
    if len(models) == 1:
        print(f"Using the only available {category} model: {models[0]}")
        return models[0]
    print(f"\nAvailable {category} models:")
    for i, m in enumerate(models, 1):
        print(f"  {i}. {m}")
    choice = input(f"Choose a {category} model (1-{len(models)}): ").strip()
    try:
        idx = int(choice) - 1
        return models[idx]
    except (ValueError, IndexError):
        print("Invalid choice, using the first one.")
        return models[0]


# ----------------------------------------------------------------------
# 5. Embedding creation function
# ----------------------------------------------------------------------
def create_embeddings(args):
    """Process SRT files and create/update embeddings database."""
    
    print("\n" + "="*60)
    print("EMBEDDING CREATION MODE")
    print("="*60)
    print(f"Timeout set to: {args.timeout} seconds")
    
    # Connect to LM Studio & choose embedding model
    print("\nConnecting to LM Studio...")
    available = get_lm_studio_models(args.api_base, args.timeout)
    
    if not available["embed"]:
        print("\nERROR: No embedding model found! Please load an embedding model in LM Studio first.")
        return False
    
    embed_model = select_model(available["embed"], "embedding")
    print(f"[OK] Using embedding model: {embed_model}")
    
    # Check folder for SRT files
    folder = args.folder
    srt_files = list(Path(folder).glob("*.srt"))
    if not srt_files:
        print(f"\nERROR: No .srt files found in {folder}")
        return False
    
    print(f"\n[OK] Found {len(srt_files)} .srt file(s)")
    
    # Initialize embedding function and Chroma
    embed_fn = LMStudioEmbeddingFunction(args.api_base, embed_model, args.timeout)
    chroma_client = chromadb.PersistentClient(path=args.db)
    collection_name = "subtitles"
    
    try:
        collection = chroma_client.get_collection(
            name=collection_name, embedding_function=embed_fn
        )
        print(f"[OK] Loaded existing collection '{collection_name}'")
        
        # Option to clear existing data
        response = input("\nDo you want to clear existing embeddings before adding new ones? (y/n): ").strip().lower()
        if response == 'y':
            chroma_client.delete_collection(collection_name)
            collection = chroma_client.create_collection(
                name=collection_name, embedding_function=embed_fn
            )
            print("[OK] Cleared existing collection and created new one")
    except Exception:
        collection = chroma_client.create_collection(
            name=collection_name, embedding_function=embed_fn
        )
        print(f"[OK] Created new collection '{collection_name}'")
    
    # Process each file
    print(f"\nProcessing files...")
    total_chunks = 0
    
    for i, srt_path in enumerate(srt_files, 1):
        file_name = srt_path.name
        print(f"  [{i}/{len(srt_files)}] {file_name}...", end=" ")
        
        try:
            text = parse_srt(str(srt_path))
            chunks = chunk_text(text, args.chunk_size, args.chunk_overlap)
            
            if not chunks:
                chunks = [text] if text.strip() else []
            
            if chunks:
                # Build IDs and metadata
                ids = [f"{file_name}_{i}" for i in range(len(chunks))]
                metas = [{"source": file_name} for _ in chunks]
                
                # Chroma will automatically embed the chunks via embed_fn when adding
                collection.add(
                    ids=ids,
                    documents=chunks,
                    metadatas=metas,
                )
                total_chunks += len(chunks)
                print(f"[OK] ({len(chunks)} chunks)")
            else:
                print("[SKIP] (empty file)")
        except Exception as e:
            print(f"[ERROR] {str(e)}")
            print(f"  Continuing with next file...")
    
    print(f"\n[SUCCESS] Total chunks created: {total_chunks}")
    return True


# ----------------------------------------------------------------------
# 6. Chat function
# ----------------------------------------------------------------------
def chat_with_subtitles(args):
    """Interactive chat with the embedded subtitles."""
    
    print("\n" + "="*60)
    print("CHAT MODE")
    print("="*60)
    print(f"Timeout set to: {args.timeout} seconds")
    
    # Check if embeddings exist
    try:
        chroma_client = chromadb.PersistentClient(path=args.db)
        collection_names = [c.name for c in chroma_client.list_collections()]
        if "subtitles" not in collection_names:
            print("\nERROR: No embeddings found! Please run embedding creation first (Option 1).")
            return
    except Exception:
        print("\nERROR: Could not access embeddings database. Please run embedding creation first (Option 1).")
        return
    
    # Connect to LM Studio & choose models
    print("\nConnecting to LM Studio...")
    available = get_lm_studio_models(args.api_base, args.timeout)
    
    # For chat, we need both models but only need to select chat model
    # (embedding model will be loaded from Chroma's metadata)
    if not available["chat"]:
        print("\nERROR: No chat model found! Please load a chat model in LM Studio first.")
        return
    
    # Get the embedding model that was used (stored in Chroma)
    embed_models_available = available["embed"]
    if not embed_models_available:
        print("\nERROR: No embedding model loaded in LM Studio. The same model used during embedding creation must be loaded for querying.")
        return
    
    embed_model = select_model(embed_models_available, "embedding")
    chat_model = select_model(available["chat"], "chat")
    
    print(f"[OK] Using embedding model: {embed_model}")
    print(f"[OK] Using chat model: {chat_model}")
    
    # Initialize embedding function and load collection
    embed_fn = LMStudioEmbeddingFunction(args.api_base, embed_model, args.timeout)
    collection = chroma_client.get_collection(
        name="subtitles", embedding_function=embed_fn
    )
    
    # Setup OpenAI client for chat with timeout
    client = OpenAI(
        base_url=args.api_base, 
        api_key="not-needed",
        timeout=args.timeout
    )
    
    print("\n" + "="*60)
    print("Ready! Ask questions about your subtitles.")
    print("Type 'exit' to quit, 'stats' to see database info, 'help' for commands.")
    print("="*60)
    
    while True:
        try:
            query = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break
        
        if not query:
            continue
        
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        
        if query.lower() == "stats":
            count = collection.count()
            print(f"\nDatabase contains {count} text chunks")
            if count > 0:
                # Get some sample sources
                sample = collection.get(limit=min(5, count), include=["metadatas"])
                sources = set(m["source"] for m in sample["metadatas"])
                print(f"Sample of files indexed: {', '.join(sources)}")
            continue
        
        if query.lower() == "help":
            print("\nCommands:")
            print("  help  - Show this help")
            print("  stats - Show database statistics")
            print("  exit  - Exit the program")
            print("  Any other text will be treated as a question")
            continue
        
        try:
            # Retrieve relevant chunks
            results = collection.query(
                query_texts=[query],
                n_results=args.top_k,
                include=["documents", "metadatas"],
            )
            docs = results["documents"][0]
            sources = results["metadatas"][0]
            
            if not docs:
                print("\nERROR: No relevant information found in the subtitles.")
                continue
            
            # Build context string with source references
            context_parts = []
            for idx, (doc, meta) in enumerate(zip(docs, sources), 1):
                context_parts.append(f"[{idx}] Source: {meta['source']}\n{doc}")
            context = "\n\n".join(context_parts)
            
            # Ask the LLM
            system_prompt = (
                "You are a helpful assistant. Answer the user's question using ONLY the "
                "provided context below. If the context does not contain enough information, "
                "say so clearly. Always reference the source files using their [number] when "
                "you use information from them. Be specific about which file(s) you're drawing from.\n\n"
                "CONTEXT:\n"
            )
            messages = [
                {"role": "system", "content": system_prompt + context},
                {"role": "user", "content": query},
            ]
            
            print("\nThinking...")
            response = client.chat.completions.create(
                model=chat_model,
                messages=messages,
                temperature=0.7,
            )
            answer = response.choices[0].message.content
            
            # Print answer + unique source files
            print("\n" + "="*60)
            print("ANSWER:")
            print("="*60)
            print(answer)
            
            unique_sources = sorted({meta["source"] for meta in sources})
            print("\n" + "-"*60)
            print("SOURCES:")
            for src in unique_sources:
                print(f"  - {src}")
            print("-"*60)
            
        except Exception as e:
            print(f"\nERROR: {str(e)}")
            print("Please check if LM Studio is running and the models are loaded.")


# ----------------------------------------------------------------------
# 7. Main menu
# ----------------------------------------------------------------------
def display_menu():
    """Display the main menu."""
    print("\n" + "="*60)
    print("SUBTITLE QUESTION ANSWERING SYSTEM")
    print("="*60)
    print("1. Create/Update Embeddings")
    print("2. Chat with Subtitles")
    print("3. Exit")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Subtitle QA with LM Studio embeddings")
    parser.add_argument("--folder", required=True, help="Folder containing .srt files")
    parser.add_argument("--db", default="./chroma_store", help="Chroma persistence directory")
    parser.add_argument("--api-base", default="http://localhost:1234/v1",
                        help="LM Studio API base URL")
    parser.add_argument("--chunk-size", type=int, default=1000,
                        help="Max characters per chunk")
    parser.add_argument("--chunk-overlap", type=int, default=200,
                        help="Overlap between chunks")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve per question")
    parser.add_argument("--timeout", type=int, default=7200,
                        help="Timeout in seconds for API calls (default: 7200 = 2 hours)")
    args = parser.parse_args()
    
    # Ensure folder path exists
    if not os.path.exists(args.folder):
        print(f"ERROR: Folder '{args.folder}' does not exist!")
        return
    
    print("\nWelcome to Subtitle QA System!")
    print(f"Subtitles folder: {args.folder}")
    print(f"Database location: {args.db}")
    print(f"LM Studio API: {args.api_base}")
    print(f"API timeout: {args.timeout} seconds")
    
    while True:
        display_menu()
        choice = input("\nSelect an option (1-3): ").strip()
        
        if choice == "1":
            create_embeddings(args)
        elif choice == "2":
            chat_with_subtitles(args)
        elif choice == "3":
            print("\nGoodbye!")
            break
        else:
            print("\nInvalid option. Please select 1, 2, or 3.")
        
        # Pause between operations
        if choice in ["1", "2"]:
            input("\nPress Enter to return to main menu...")


if __name__ == "__main__":
    main()