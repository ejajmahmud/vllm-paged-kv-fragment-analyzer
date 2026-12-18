"""Core PagedAttention KV-cache block table fragmentation and preemption analyzer."""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple


class KvAnalyzerError(ValueError):
    """Raised when KV pool configuration or sequence block tables are invalid."""


@dataclass(frozen=True)
class KvPoolConfig:
    """Configuration of the physical KV-cache block pool."""

    total_blocks: int
    block_size_tokens: int = 16
    bytes_per_token_kv: int = 131072
    preemption_warning_util: float = 0.80
    preemption_critical_util: float = 0.92

    def __post_init__(self) -> None:
        if self.total_blocks <= 0:
            raise KvAnalyzerError("total_blocks must be positive")
        if self.block_size_tokens <= 0:
            raise KvAnalyzerError("block_size_tokens must be positive")
        if self.bytes_per_token_kv <= 0:
            raise KvAnalyzerError("bytes_per_token_kv must be positive")
        if not (0.0 < self.preemption_warning_util < self.preemption_critical_util <= 1.0):
            raise KvAnalyzerError("Invalid preemption utilization thresholds")


@dataclass(frozen=True)
class SequenceKvState:
    """Logical and physical block mapping for one active sequence."""

    seq_id: str
    logical_tokens: int
    physical_blocks: Tuple[int, ...]
    prefix_hash: Optional[str] = None
    shared_prefix_blocks: int = 0
    pending_decode_tokens: int = 0
    priority: int = 0


@dataclass(frozen=True)
class SequenceFragmentMetrics:
    """Per-sequence fragmentation and CoW sharing breakdown."""

    seq_id: str
    logical_tokens: int
    allocated_blocks: int
    tail_slack_tokens: int
    internal_frag_pct: float
    shared_blocks: int
    additional_blocks_needed: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "logical_tokens": self.logical_tokens,
            "allocated_blocks": self.allocated_blocks,
            "tail_slack_tokens": self.tail_slack_tokens,
            "internal_frag_pct": round(self.internal_frag_pct, 4),
            "shared_blocks": self.shared_blocks,
            "additional_blocks_needed": self.additional_blocks_needed,
        }


@dataclass(frozen=True)
class KvPoolReport:
    """Aggregate KV pool fragmentation, CoW efficiency, and preemption risk report."""

    total_blocks: int
    used_unique_blocks: int
    free_blocks: int
    logical_tokens_total: int
    allocated_slot_capacity: int
    pool_utilization: float
    internal_fragmentation_pct: float
    external_fragmentation_ratio: float
    largest_contiguous_free_run: int
    cow_saved_blocks: int
    cow_saved_bytes: int
    projected_blocks_needed: int
    headroom_blocks_after_growth: int
    risk_level: str
    recommended_block_size: int
    eviction_candidates: Tuple[str, ...]
    sequences: Tuple[SequenceFragmentMetrics, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_blocks": self.total_blocks,
            "used_unique_blocks": self.used_unique_blocks,
            "free_blocks": self.free_blocks,
            "logical_tokens_total": self.logical_tokens_total,
            "allocated_slot_capacity": self.allocated_slot_capacity,
            "pool_utilization": round(self.pool_utilization, 4),
            "internal_fragmentation_pct": round(self.internal_fragmentation_pct, 4),
            "external_fragmentation_ratio": round(self.external_fragmentation_ratio, 4),
            "largest_contiguous_free_run": self.largest_contiguous_free_run,
            "cow_saved_blocks": self.cow_saved_blocks,
            "cow_saved_bytes": self.cow_saved_bytes,
            "projected_blocks_needed": self.projected_blocks_needed,
            "headroom_blocks_after_growth": self.headroom_blocks_after_growth,
            "risk_level": self.risk_level,
            "recommended_block_size": self.recommended_block_size,
            "eviction_candidates": list(self.eviction_candidates),
            "sequences": [s.to_dict() for s in self.sequences],
        }


def _largest_free_run(total_blocks: int, used_blocks: Set[int]) -> Tuple[int, int]:
    free_count = total_blocks - len(used_blocks)
    if free_count == 0:
        return 0, 0
    best = 0
    cur = 0
    for idx in range(total_blocks):
        if idx in used_blocks:
            if cur > best:
                best = cur
            cur = 0
        else:
            cur += 1
    if cur > best:
        best = cur
    return free_count, best


def recommend_block_size(
    sequence_lengths: Sequence[int],
    candidates: Sequence[int] = (8, 16, 32, 64),
    metadata_overhead_ratio_per_block: float = 0.015,
) -> int:
    """Pick the block size minimizing tail slack plus block-table management overhead."""
    if not sequence_lengths:
        return 16
    valid = [c for c in candidates if c > 0]
    if not valid:
        raise KvAnalyzerError("candidates must contain positive integers")
    best_size = valid[0]
    best_score = float("inf")
    avg_len = sum(max(1, x) for x in sequence_lengths) / len(sequence_lengths)
    for bsize in valid:
        slack_sum = 0.0
        blocks_sum = 0
        for length in sequence_lengths:
            n = max(1, length)
            blocks = math.ceil(n / bsize)
            blocks_sum += blocks
            slack_sum += blocks * bsize - n
        waste_ratio = slack_sum / max(1.0, sum(max(1, x) for x in sequence_lengths))
        table_penalty = metadata_overhead_ratio_per_block * (blocks_sum / len(sequence_lengths)) / max(1.0, avg_len / 16.0)
        score = waste_ratio + table_penalty
        if score < best_score:
            best_score = score
            best_size = bsize
    return best_size


def analyze_kv_pool(pool: KvPoolConfig, sequences: Sequence[SequenceKvState]) -> KvPoolReport:
    """Analyze internal/external fragmentation, CoW sharing savings, and preemption risk."""
    block_refcounts: Dict[int, int] = {}
    seq_metrics: List[SequenceFragmentMetrics] = []
    seen_ids: Set[str] = set()
    total_logical_tokens = 0
    total_logical_slots = 0
    total_tail_slack = 0
    total_projected_blocks = 0

    for seq in sequences:
        if not seq.seq_id:
            raise KvAnalyzerError("Sequence seq_id must be non-empty")
        if seq.seq_id in seen_ids:
            raise KvAnalyzerError(f"Duplicate seq_id: {seq.seq_id}")
        seen_ids.add(seq.seq_id)
        if seq.logical_tokens < 0 or seq.pending_decode_tokens < 0:
            raise KvAnalyzerError(f"Negative token count for {seq.seq_id}")

        required_blocks = math.ceil(seq.logical_tokens / pool.block_size_tokens) if seq.logical_tokens > 0 else 0
        if len(seq.physical_blocks) < required_blocks:
            raise KvAnalyzerError(
                f"Sequence {seq.seq_id} has {len(seq.physical_blocks)} blocks, needs >= {required_blocks}"
            )
        if len(set(seq.physical_blocks)) != len(seq.physical_blocks):
            raise KvAnalyzerError(f"Sequence {seq.seq_id} maps the same physical block twice")

        for blk in seq.physical_blocks:
            if blk < 0 or blk >= pool.total_blocks:
                raise KvAnalyzerError(f"Physical block {blk} out of range [0, {pool.total_blocks})")
            block_refcounts[blk] = block_refcounts.get(blk, 0) + 1

        alloc_cnt = len(seq.physical_blocks)
        slot_cap = alloc_cnt * pool.block_size_tokens
        tail_slack = max(0, slot_cap - seq.logical_tokens)
        frag_pct = (tail_slack / slot_cap * 100.0) if slot_cap > 0 else 0.0

        current_tail_free = tail_slack
        remaining_growth = max(0, seq.pending_decode_tokens - current_tail_free)
        extra_blocks = math.ceil(remaining_growth / pool.block_size_tokens) if remaining_growth > 0 else 0

        total_logical_tokens += seq.logical_tokens
        total_logical_slots += slot_cap
        total_tail_slack += tail_slack
        total_projected_blocks += extra_blocks

        seq_metrics.append(
            SequenceFragmentMetrics(
                seq_id=seq.seq_id,
                logical_tokens=seq.logical_tokens,
                allocated_blocks=alloc_cnt,
                tail_slack_tokens=tail_slack,
                internal_frag_pct=frag_pct,
                shared_blocks=min(seq.shared_prefix_blocks, alloc_cnt),
                additional_blocks_needed=extra_blocks,
            )
        )

    used_unique = len(block_refcounts)
    free_blocks, largest_run = _largest_free_run(pool.total_blocks, set(block_refcounts.keys()))
    ext_frag = (1.0 - (largest_run / free_blocks)) if free_blocks > 0 else 0.0
    util = used_unique / pool.total_blocks
    internal_frag_pct = (total_tail_slack / total_logical_slots * 100.0) if total_logical_slots > 0 else 0.0

    total_block_refs = sum(block_refcounts.values())
    cow_saved_blocks = max(0, total_block_refs - used_unique)
    cow_saved_bytes = cow_saved_blocks * pool.block_size_tokens * pool.bytes_per_token_kv
    headroom = free_blocks - total_projected_blocks

    if headroom < 0 or util >= pool.preemption_critical_util:
        risk = "critical"
    elif util >= pool.preemption_warning_util or headroom <= max(2, int(0.05 * pool.total_blocks)):
        risk = "elevated"
    else:
        risk = "healthy"

    # Eviction candidates: lowest priority first, then most exclusively owned blocks
    exclusive_counts: Dict[str, int] = {}
    for seq in sequences:
        exclusive_counts[seq.seq_id] = sum(1 for b in seq.physical_blocks if block_refcounts.get(b, 0) == 1)
    ordered = sorted(
        sequences,
        key=lambda s: (s.priority, -exclusive_counts[s.seq_id], -s.pending_decode_tokens, s.seq_id),
    )
    evict_candidates = tuple(s.seq_id for s in ordered[:3]) if risk != "healthy" else ()

    rec_bsize = recommend_block_size([s.logical_tokens for s in sequences])
    return KvPoolReport(
        total_blocks=pool.total_blocks,
        used_unique_blocks=used_unique,
        free_blocks=free_blocks,
        logical_tokens_total=total_logical_tokens,
        allocated_slot_capacity=total_logical_slots,
        pool_utilization=util,
        internal_fragmentation_pct=internal_frag_pct,
        external_fragmentation_ratio=ext_frag,
        largest_contiguous_free_run=largest_run,
        cow_saved_blocks=cow_saved_blocks,
        cow_saved_bytes=cow_saved_bytes,
        projected_blocks_needed=total_projected_blocks,
        headroom_blocks_after_growth=headroom,
        risk_level=risk,
        recommended_block_size=rec_bsize,
        eviction_candidates=evict_candidates,
        sequences=tuple(seq_metrics),
    )


def parse_kv_payload(payload: Mapping[str, Any]) -> Tuple[KvPoolConfig, List[SequenceKvState]]:
    """Parse JSON-compatible dict into KvPoolConfig and SequenceKvState list."""
    pool_raw = payload["pool"]
    pool = KvPoolConfig(
        total_blocks=int(pool_raw["total_blocks"]),
        block_size_tokens=int(pool_raw.get("block_size_tokens", 16)),
        bytes_per_token_kv=int(pool_raw.get("bytes_per_token_kv", 131072)),
        preemption_warning_util=float(pool_raw.get("preemption_warning_util", 0.80)),
        preemption_critical_util=float(pool_raw.get("preemption_critical_util", 0.92)),
    )
    seqs = [
        SequenceKvState(
            seq_id=str(item["seq_id"]),
            logical_tokens=int(item["logical_tokens"]),
            physical_blocks=tuple(int(b) for b in item["physical_blocks"]),
            prefix_hash=item.get("prefix_hash"),
            shared_prefix_blocks=int(item.get("shared_prefix_blocks", 0)),
            pending_decode_tokens=int(item.get("pending_decode_tokens", 0)),
            priority=int(item.get("priority", 0)),
        )
        for item in payload["sequences"]
    ]
    return pool, seqs
