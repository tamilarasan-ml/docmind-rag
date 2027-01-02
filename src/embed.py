
import os
import json
from functools import lru_cache

import streamlit as st
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()


def _get_config_value(name: str):
    """Resolve configuration from environment first, then Streamlit secrets."""
    value = os.getenv(name)

    if value and value.strip():
        return value.strip()

    try:
        value = st.secrets.get(name)
    except Exception:
        value = None

    if value is not None and str(value).strip():
        return str(value).strip()

    return None


def _get_required_config(name: str):
    value = _get_config_value(name)

    if not value:
        raise ValueError(f"Required Azure OpenAI configuration is missing: {name}")

    return value


@lru_cache(maxsize=1)
def _get_client():
    """Create the Azure OpenAI client lazily using runtime configuration."""
    return AzureOpenAI(
        azure_endpoint=_get_required_config("AZURE_OPENAI_ENDPOINT"),
        api_key=_get_required_config("AZURE_OPENAI_API_KEY"),
        api_version=_get_required_config("AZURE_OPENAI_API_VERSION"),
    )


def get_embedding(text):
    embedding_deployment = _get_required_config(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    )

    response = _get_client().embeddings.create(
        model=embedding_deployment,
        input=text
    )

    return response.data[0].embedding


def get_embeddings(texts):
    if not texts:
        raise ValueError("No texts provided for batch embedding.")

    embedding_deployment = _get_required_config(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    )

    response = _get_client().embeddings.create(
        model=embedding_deployment,
        input=texts,
    )

    return response.data

if __name__ == "__main__":
    # Load the chunks we created in Day 2
    with open(os.path.join("data", "chunks.json"), "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} chunks. Generating embeddings...")

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk["text"])
        chunk["embedding"] = embedding
        print(f"  [{i+1}/{len(chunks)}] chunk_{chunk['id']} → vector of length {len(embedding)}")

    # Save chunks WITH embeddings to a new file
    output_path = os.path.join("data", "chunks_with_embeddings.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"\nSaved embedded chunks to {output_path}")