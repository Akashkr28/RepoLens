"""Everything the endpoints share, created once when the server starts."""

from dataclasses import dataclass

from repolens.answer.answerer import Answerer
from repolens.answer.build import build_llm
from repolens.config import Settings
from repolens.observability.prometheus import PrometheusMetrics
from repolens.observability.recorder import TraceRecorder
from repolens.observability.store import TraceStore
from repolens.retrieval.build import build_cached_retriever
from repolens.retrieval.cache import CachedRetriever


@dataclass
class Services:
    settings: Settings
    retriever: CachedRetriever
    answerer: Answerer
    recorder: TraceRecorder


def build_services() -> Services:
    settings = Settings()
    recorder = TraceRecorder(TraceStore(settings.data_dir / "repolens.db"), PrometheusMetrics())
    retriever = build_cached_retriever(settings, settings.repo, settings.retrieval_mode)
    answerer = Answerer(retriever, build_llm(settings), settings, recorder)
    return Services(settings, retriever, answerer, recorder)
