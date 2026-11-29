"""Accès aux modèles (LLM et embeddings), choisis par variables d'environnement.

    LLM_PROVIDER=ollama   modèle local gratuit (https://ollama.com), ex. llama3.2:3b
    LLM_PROVIDER=watsonx  IBM watsonx.ai (modèles Granite), comme dans les cours IBM
    LLM_PROVIDER=none     pas de LLM : le projet fonctionne en mode "règles seules"

Toutes les classes exposent la même méthode `complete(system, user, json_mode)` :
le reste du code ne dépend pas du fournisseur choisi.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable, Protocol


def load_env_file(path: Path | None = None) -> None:
    """Lit le fichier .env à la racine du projet (sans écraser les variables déjà définies)."""
    path = path or Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, json_mode: bool = False) -> str: ...


class OllamaLLM:
    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: int = 180):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama/{self.model}"

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        import requests

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0},   # réponses reproductibles
        }
        if json_mode:
            payload["format"] = "json"
        response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()["message"]["content"]


class WatsonxLLM:
    """IBM watsonx.ai via langchain-ibm. Variables : WATSONX_APIKEY, WATSONX_PROJECT_ID,
    WATSONX_URL (ex. https://eu-de.ml.cloud.ibm.com), WATSONX_MODEL."""

    def __init__(self, model: str | None = None):
        from langchain_ibm import ChatWatsonx

        self.model = model or os.getenv("WATSONX_MODEL", "ibm/granite-3-3-8b-instruct")
        self.name = f"watsonx/{self.model}"
        self.chat = ChatWatsonx(
            model_id=self.model,
            url=os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
            project_id=os.environ["WATSONX_PROJECT_ID"],
            params={"temperature": 0, "max_tokens": 900},
        )

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        if json_mode:
            user += "\n\nRéponds uniquement avec l'objet JSON, sans texte autour."
        return self.chat.invoke([("system", system), ("human", user)]).content


class FakeLLM:
    """Faux modèle pour les tests : renvoie une réponse écrite à l'avance."""

    def __init__(self, reply: str | Callable[[str, str], str]):
        self.reply = reply
        self.name = "fake"
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        self.calls.append((system, user))
        return self.reply(system, user) if callable(self.reply) else self.reply


def get_llm(provider: str | None = None) -> LLM | None:
    load_env_file()
    provider = (provider or os.getenv("LLM_PROVIDER", "none")).lower()
    if provider == "ollama":
        return OllamaLLM()
    if provider == "watsonx":
        return WatsonxLLM()
    return None


def get_embeddings(provider: str | None = None):
    """Modèle d'embeddings multilingue (les rapports sont en français)."""
    load_env_file()
    provider = (provider or os.getenv("LLM_PROVIDER", "none")).lower()
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=os.getenv("OLLAMA_EMBED_MODEL", "bge-m3"),
                                base_url=os.getenv("OLLAMA_URL", "http://localhost:11434"))
    if provider == "watsonx":
        from langchain_ibm import WatsonxEmbeddings

        return WatsonxEmbeddings(
            model_id=os.getenv("WATSONX_EMBED_MODEL", "ibm/granite-embedding-278m-multilingual"),
            url=os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
            project_id=os.environ["WATSONX_PROJECT_ID"],
        )
    return None


def parse_json_object(text: str) -> dict:
    """Premier objet JSON d'une réponse de LLM (tolère un texte ou des ``` autour)."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Pas d'objet JSON dans la réponse : {text[:200]!r}")
    return json.loads(match.group(0))
