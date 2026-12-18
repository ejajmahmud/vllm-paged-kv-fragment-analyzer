"""CLI entrypoint for vllm-paged-kv-fragment-analyzer."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import KvAnalyzerError, analyze_kv_pool, parse_kv_payload


def _demo_payload() -> Dict[str, Any]:
    return {
        "pool": {"total_blocks": 32, "block_size_tokens": 16, "bytes_per_token_kv": 131072},
        "sequences": [
            {
                "seq_id": "chat-sys-1",
                "logical_tokens": 50,
                "physical_blocks": [0, 1, 2, 3],
                "prefix_hash": "agent-prompt-v3",
                "shared_prefix_blocks": 2,
                "pending_decode_tokens": 32,
                "priority": 1,
            },
            {
                "seq_id": "chat-sys-2",
                "logical_tokens": 37,
                "physical_blocks": [0, 1, 5],
                "prefix_hash": "agent-prompt-v3",
                "shared_prefix_blocks": 2,
                "pending_decode_tokens": 20,
                "priority": 0,
            },
            {
                "seq_id": "batch-doc-9",
                "logical_tokens": 81,
                "physical_blocks": [8, 9, 10, 11, 12, 13],
                "pending_decode_tokens": 48,
                "priority": -1,
            },
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vllm-paged-kv-fragment-analyzer",
        description="Analyze PagedAttention KV-cache fragmentation, CoW savings, and preemption risk.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in KV pool analysis demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with {pool, sequences}")
    args = parser.parse_args(argv)

    if args.demo:
        pool, seqs = parse_kv_payload(_demo_payload())
        report = analyze_kv_pool(pool, seqs)
        print(json.dumps({"demo": True, "report": report.to_dict()}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        pool, seqs = parse_kv_payload(raw)
        report = analyze_kv_pool(pool, seqs)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, KvAnalyzerError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
