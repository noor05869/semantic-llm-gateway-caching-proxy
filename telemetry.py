"""
⚡ Real-Time Telemetry & Tokenomics Engine (telemetry.py)

Enterprise observability collector for the Semantic LLM Gateway:
1. Thread-safe ring buffer of recent request events (for live traffic waterfall).
2. Cumulative Tokenomics: Total spend ($), dollars saved ($), and tokens saved.
3. Cache Analytics: Hit ratio (%), exact vs. semantic hits, and misses.
4. Latency Percentiles: p50 (median), p95, and p99 using NumPy.
5. Multi-format Export: JSON summary (for Dashboard) & Prometheus text format.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional
import numpy as np

# Ensure UTF-8 output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


@dataclass
class RequestEvent:
    """Single gateway transaction record."""
    timestamp: float
    prompt_preview: str
    cache_status: str          # "HIT" or "MISS"
    lookup_type: str           # "EXACT_HIT", "SEMANTIC_HIT", or "MISS"
    similarity_score: float
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float
    savings_usd: float
    is_failover: bool = False


class TelemetryCollector:
    """
    Thread-safe telemetry aggregator tracking gateway performance,
    cache efficiency, and FinOps cost savings in real time.
    """

    def __init__(self, max_history: int = 1000):
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._max_history = max_history

        # Circular buffer of recent events for percentile math & dashboard feed
        self._events: Deque[RequestEvent] = deque(maxlen=max_history)

        # Cumulative counters (never lost even when ring buffer wraps)
        self._total_requests: int = 0
        self._exact_hits: int = 0
        self._semantic_hits: int = 0
        self._cache_misses: int = 0
        self._failovers: int = 0

        self._total_tokens_processed: int = 0
        self._total_tokens_saved: int = 0
        self._total_cost_usd: float = 0.0
        self._total_savings_usd: float = 0.0

        # Per-model counters
        self._model_counts: Dict[str, int] = defaultdict(int)
        self._model_costs: Dict[str, float] = defaultdict(float)

    def record(
        self,
        prompt: str,
        cache_status: str,
        lookup_type: str,
        similarity_score: float,
        model_used: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        cost_usd: float,
        savings_usd: float,
        is_failover: bool = False,
    ) -> RequestEvent:
        """Record a completed gateway request atomically."""
        total_tokens = prompt_tokens + completion_tokens
        preview = prompt.strip().replace("\n", " ")
        if len(preview) > 80:
            preview = preview[:77] + "..."

        event = RequestEvent(
            timestamp=time.time(),
            prompt_preview=preview,
            cache_status=cache_status,
            lookup_type=lookup_type,
            similarity_score=round(similarity_score, 4),
            model_used=model_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost_usd, 7),
            savings_usd=round(savings_usd, 7),
            is_failover=is_failover,
        )

        with self._lock:
            self._events.append(event)
            self._total_requests += 1

            if cache_status == "HIT":
                if lookup_type == "EXACT_HIT":
                    self._exact_hits += 1
                else:
                    self._semantic_hits += 1
                self._total_tokens_saved += total_tokens
            else:
                self._cache_misses += 1

            if is_failover:
                self._failovers += 1

            self._total_tokens_processed += total_tokens
            self._total_cost_usd += cost_usd
            self._total_savings_usd += savings_usd

            self._model_counts[model_used] += 1
            self._model_costs[model_used] += cost_usd

        return event

    @staticmethod
    def _compute_percentiles(values: List[float]) -> Dict[str, float]:
        """Compute p50, p95, p99, and avg latency in milliseconds."""
        if not values:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "avg": 0.0}
        arr = np.array(values, dtype=np.float64)
        return {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "avg": round(float(np.mean(arr)), 2),
        }

    def get_summary(self, recent_limit: int = 20) -> Dict[str, Any]:
        """Return full JSON telemetry snapshot for API & dashboard consumers."""
        with self._lock:
            total_hits = self._exact_hits + self._semantic_hits
            hit_ratio = (
                (total_hits / self._total_requests) * 100.0
                if self._total_requests > 0
                else 0.0
            )

            all_latencies = [e.latency_ms for e in self._events]
            hit_latencies = [e.latency_ms for e in self._events if e.cache_status == "HIT"]
            miss_latencies = [e.latency_ms for e in self._events if e.cache_status == "MISS"]

            recent_events = [
                asdict(e) for e in list(self._events)[-recent_limit:][::-1]
            ]

            return {
                "uptime_seconds": round(time.time() - self._started_at, 1),
                "requests": {
                    "total": self._total_requests,
                    "cache_hits": total_hits,
                    "exact_hits": self._exact_hits,
                    "semantic_hits": self._semantic_hits,
                    "cache_misses": self._cache_misses,
                    "cache_hit_ratio_pct": round(hit_ratio, 2),
                    "failovers_triggered": self._failovers,
                },
                "tokenomics": {
                    "total_tokens_processed": self._total_tokens_processed,
                    "total_tokens_saved": self._total_tokens_saved,
                    "total_cost_usd": round(self._total_cost_usd, 6),
                    "total_savings_usd": round(self._total_savings_usd, 6),
                },
                "latency_ms": {
                    "overall": self._compute_percentiles(all_latencies),
                    "cache_hit_avg": round(float(np.mean(hit_latencies)), 2) if hit_latencies else 0.0,
                    "cache_miss_avg": round(float(np.mean(miss_latencies)), 2) if miss_latencies else 0.0,
                },
                "model_breakdown": {
                    model: {
                        "requests": self._model_counts[model],
                        "cost_usd": round(self._model_costs[model], 6),
                    }
                    for model in sorted(self._model_counts.keys())
                },
                "recent_requests": recent_events,
            }

    def to_prometheus(self) -> str:
        """Render metrics in Prometheus text exposition format (v0.0.4)."""
        summary = self.get_summary()
        req = summary["requests"]
        tok = summary["tokenomics"]
        lat = summary["latency_ms"]["overall"]

        lines = [
            "# HELP gateway_requests_total Total number of gateway requests processed",
            "# TYPE gateway_requests_total counter",
            f"gateway_requests_total {req['total']}",
            "",
            "# HELP gateway_cache_hits_total Total number of cache hits",
            "# TYPE gateway_cache_hits_total counter",
            f"gateway_cache_hits_total{{type=\"exact\"}} {req['exact_hits']}",
            f"gateway_cache_hits_total{{type=\"semantic\"}} {req['semantic_hits']}",
            "",
            "# HELP gateway_cache_misses_total Total number of cache misses",
            "# TYPE gateway_cache_misses_total counter",
            f"gateway_cache_misses_total {req['cache_misses']}",
            "",
            "# HELP gateway_cache_hit_ratio Percentage of requests served from cache",
            "# TYPE gateway_cache_hit_ratio gauge",
            f"gateway_cache_hit_ratio {req['cache_hit_ratio_pct']}",
            "",
            "# HELP gateway_failovers_total Total automated model failovers triggered",
            "# TYPE gateway_failovers_total counter",
            f"gateway_failovers_total {req['failovers_triggered']}",
            "",
            "# HELP gateway_tokens_saved_total Total tokens avoided via semantic caching",
            "# TYPE gateway_tokens_saved_total counter",
            f"gateway_tokens_saved_total {tok['total_tokens_saved']}",
            "",
            "# HELP gateway_cost_usd_total Cumulative upstream LLM spend in USD",
            "# TYPE gateway_cost_usd_total counter",
            f"gateway_cost_usd_total {tok['total_cost_usd']}",
            "",
            "# HELP gateway_savings_usd_total Cumulative USD saved via caching & routing",
            "# TYPE gateway_savings_usd_total counter",
            f"gateway_savings_usd_total {tok['total_savings_usd']}",
            "",
            "# HELP gateway_latency_ms Gateway response latency percentiles in milliseconds",
            "# TYPE gateway_latency_ms gauge",
            f"gateway_latency_ms{{quantile=\"0.50\"}} {lat['p50']}",
            f"gateway_latency_ms{{quantile=\"0.95\"}} {lat['p95']}",
            f"gateway_latency_ms{{quantile=\"0.99\"}} {lat['p99']}",
        ]
        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        """Reset all telemetry counters and history."""
        with self._lock:
            self._started_at = time.time()
            self._events.clear()
            self._total_requests = 0
            self._exact_hits = 0
            self._semantic_hits = 0
            self._cache_misses = 0
            self._failovers = 0
            self._total_tokens_processed = 0
            self._total_tokens_saved = 0
            self._total_cost_usd = 0.0
            self._total_savings_usd = 0.0
            self._model_counts.clear()
            self._model_costs.clear()


# =====================================================================
# Standalone Verification Suite
# =====================================================================
if __name__ == "__main__":
    print("=" * 65)
    print("Real-Time Telemetry & Tokenomics: Verification Suite")
    print("=" * 65)

    collector = TelemetryCollector()

    # Simulate realistic mixed traffic (2 Misses, 2 Semantic Hits, 1 Exact Hit, 1 Failover)
    simulated_events = [
        ("How do I reset my password?", "MISS", "MISS", 0.12, "gemini-3.5-flash", 14, 45, 1450.0, 0.000015, 0.000228, False),
        ("Steps to reset my password", "HIT", "SEMANTIC_HIT", 0.94, "gemini-3.5-flash", 14, 45, 8.4, 0.0, 0.000243, False),
        ("Architect a multi-region Kafka system", "MISS", "MISS", 0.31, "gemini-3.5-flash", 22, 310, 2890.0, 0.000095, 0.001480, True),
        ("How do I reset my password?", "HIT", "EXACT_HIT", 1.00, "gemini-3.5-flash", 14, 45, 0.8, 0.0, 0.000243, False),
        ("Guide for password reset", "HIT", "SEMANTIC_HIT", 0.91, "gemini-3.5-flash", 14, 45, 7.9, 0.0, 0.000243, False),
    ]

    for ev in simulated_events:
        collector.record(*ev)

    summary = collector.get_summary()
    print("\n📊 JSON Telemetry Snapshot:")
    print(f"• Total Requests:     {summary['requests']['total']}")
    print(f"• Cache Hit Ratio:    {summary['requests']['cache_hit_ratio_pct']}% ({summary['requests']['cache_hits']} hits / {summary['requests']['cache_misses']} misses)")
    print(f"• Tokens Saved:       {summary['tokenomics']['total_tokens_saved']}")
    print(f"• Actual Cost (USD):  ${summary['tokenomics']['total_cost_usd']:.6f}")
    print(f"• Total Saved (USD):  ${summary['tokenomics']['total_savings_usd']:.6f}")
    print(f"• Failovers Tracked:  {summary['requests']['failovers_triggered']}")
    print(f"• Latency Percentiles: p50={summary['latency_ms']['overall']['p50']}ms | p95={summary['latency_ms']['overall']['p95']}ms | p99={summary['latency_ms']['overall']['p99']}ms")
    print(f"• Hit Avg vs Miss Avg: {summary['latency_ms']['cache_hit_avg']}ms vs {summary['latency_ms']['cache_miss_avg']}ms")

    assert summary["requests"]["total"] == 5
    assert summary["requests"]["cache_hits"] == 3
    assert summary["requests"]["cache_hit_ratio_pct"] == 60.0
    assert summary["requests"]["failovers_triggered"] == 1
    assert summary["tokenomics"]["total_tokens_saved"] == 177

    prom_output = collector.to_prometheus()
    print("\n📈 Prometheus Metrics Preview:")
    for line in prom_output.splitlines()[:12]:
        print("  ", line)
    assert "gateway_cache_hit_ratio 60.0" in prom_output

    print("\n" + "=" * 65)
    print("🎯 Step 6 Verification Complete: Telemetry & FinOps Engine Ready!")
    print("=" * 65)
