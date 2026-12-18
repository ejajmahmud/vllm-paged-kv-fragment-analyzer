"""Unit tests for vllm-paged-kv-fragment-analyzer."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from vllm_paged_kv_fragment_analyzer import (
    KvAnalyzerError,
    KvPoolConfig,
    SequenceKvState,
    analyze_kv_pool,
    recommend_block_size,
)
from vllm_paged_kv_fragment_analyzer.cli import main as cli_main


class TestVllmPagedKvFragmentAnalyzer(unittest.TestCase):
    def test_cow_prefix_sharing_and_internal_fragmentation(self) -> None:
        pool = KvPoolConfig(total_blocks=64, block_size_tokens=16, bytes_per_token_kv=1024)
        seqs = [
            SequenceKvState("s1", logical_tokens=34, physical_blocks=(0, 1, 2), shared_prefix_blocks=2),
            SequenceKvState("s2", logical_tokens=33, physical_blocks=(0, 1, 3), shared_prefix_blocks=2),
        ]
        rep = analyze_kv_pool(pool, seqs)
        self.assertEqual(rep.used_unique_blocks, 4)
        self.assertEqual(rep.cow_saved_blocks, 2)
        self.assertEqual(rep.cow_saved_bytes, 2 * 16 * 1024)
        # s1 slack = 48-34 = 14, s2 slack = 48-33 = 15, total slots = 96
        self.assertAlmostEqual(rep.internal_fragmentation_pct, (29 / 96) * 100.0, places=3)

    def test_external_fragmentation_contiguous_run(self) -> None:
        pool = KvPoolConfig(total_blocks=10, block_size_tokens=8)
        # Used blocks 0, 2, 4, 6, 8 -> 5 free blocks each of run length 1
        seqs = [SequenceKvState("s1", logical_tokens=40, physical_blocks=(0, 2, 4, 6, 8))]
        rep = analyze_kv_pool(pool, seqs)
        self.assertEqual(rep.free_blocks, 5)
        self.assertEqual(rep.largest_contiguous_free_run, 1)
        self.assertAlmostEqual(rep.external_fragmentation_ratio, 0.8, places=4)

    def test_critical_preemption_risk_and_eviction_candidates(self) -> None:
        pool = KvPoolConfig(total_blocks=10, block_size_tokens=16)
        seqs = [
            SequenceKvState("vip", logical_tokens=48, physical_blocks=(0, 1, 2), priority=10, pending_decode_tokens=32),
            SequenceKvState("low", logical_tokens=64, physical_blocks=(3, 4, 5, 6), priority=-5, pending_decode_tokens=64),
        ]
        rep = analyze_kv_pool(pool, seqs)
        self.assertEqual(rep.risk_level, "critical")
        self.assertLess(rep.headroom_blocks_after_growth, 0)
        self.assertEqual(rep.eviction_candidates[0], "low")

    def test_rejects_invalid_block_tables_and_duplicates(self) -> None:
        pool = KvPoolConfig(total_blocks=8, block_size_tokens=16)
        with self.assertRaises(KvAnalyzerError):
            analyze_kv_pool(pool, [SequenceKvState("s1", logical_tokens=20, physical_blocks=(0,))])
        with self.assertRaises(KvAnalyzerError):
            analyze_kv_pool(pool, [SequenceKvState("s1", logical_tokens=16, physical_blocks=(9,))])
        with self.assertRaises(KvAnalyzerError):
            analyze_kv_pool(
                pool,
                [
                    SequenceKvState("dup", logical_tokens=10, physical_blocks=(0,)),
                    SequenceKvState("dup", logical_tokens=10, physical_blocks=(1,)),
                ],
            )

    def test_recommend_block_size_prefers_small_for_short_prompts(self) -> None:
        bsize = recommend_block_size([10, 14, 15, 22, 24])
        self.assertEqual(bsize, 8)

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["demo"])
        self.assertIn("risk_level", parsed["report"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "kv.json"
            p.write_text(
                json.dumps(
                    {
                        "pool": {"total_blocks": 16, "block_size_tokens": 16},
                        "sequences": [
                            {"seq_id": "q1", "logical_tokens": 20, "physical_blocks": [0, 1], "pending_decode_tokens": 4}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            res = json.loads(out.getvalue())
            self.assertEqual(res["used_unique_blocks"], 2)
            self.assertEqual(res["risk_level"], "healthy")
