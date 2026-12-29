"""Everything the endpoints share, created once when the server starts."""

from dataclasses import dataclass

from repolens.answer.answerer import Answerer
from repolens.answer.build import build_capped_llm, build_llm
from repolens.api.limits import Limits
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
    limits: Limits


def build_services() -> Services:
    settings = Settings()
    recorder = TraceRecorder(TraceStore(settings.data_dir / "repolens.db"), PrometheusMetrics())
    retriever = build_cached_retriever(settings, settings.repo, settings.retrieval_mode)
    llm = build_capped_llm(settings) if settings.demo_mode else build_llm(settings)
    answerer = Answerer(retriever, llm, settings, recorder)
    limits = Limits(
        settings.heavy_requests_per_minute,
        settings.light_requests_per_minute,
        settings.max_running_requests,
    )
    return Services(settings, retriever, answerer, recorder, limits)
