"""vLLM Paged KV Fragment Analyzer: analyzes PagedAttention block tables and preemption risk."""
from .core import (
    KvAnalyzerError,
    KvPoolConfig,
    KvPoolReport,
    SequenceFragmentMetrics,
    SequenceKvState,
    analyze_kv_pool,
    recommend_block_size,
)

__version__ = "0.1.0"
__all__ = [
    "KvAnalyzerError",
    "KvPoolConfig",
    "KvPoolReport",
    "SequenceFragmentMetrics",
    "SequenceKvState",
    "analyze_kv_pool",
    "recommend_block_size",
]
