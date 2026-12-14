"""Unit tests for Phase B11 parameterized verifier helpers & audited long-context graders."""
from __future__ import annotations

import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from run_b11_qwen7b_long_quality import (
    extract_mcq_clean,
    grade_longbench_pro_zh,
    paired_binary_stats,
    paired_cont_stats,
)


def test_extract_mcq_clean_blocks_word_prefix_bug():
    # Historical grade_mcq bug: 'answer is clear/definitely/between' matched C/D/B without word boundary!
    assert extract_mcq_clean("The answer is clear from section 2. Final Answer: \\boxed{D}") == "D"
    assert extract_mcq_clean("The answer is definitely not A, so the correct answer is B.") == "B"
    assert extract_mcq_clean("The answer is between option A and C. Final Answer: C") == "C"
    assert extract_mcq_clean("Therefore, the answer is **(A)**.") == "A"
    assert extract_mcq_clean("The answer is clear and concise.") is None


def test_grade_longbench_pro_zh_marker_and_recall():
    txt = "简要思考过程...\n[答案]\nD6\nD5\nD1\nD3\nD2\nD4"
    g = grade_longbench_pro_zh(txt, ["D6", "D5", "D1", "D3", "D2", "D4"])
    assert g["item_recall"] == 1.0
    assert g["char_f1"] == 1.0
    assert g["exact_all"] is True

    g_partial = grade_longbench_pro_zh("[答案]\nD6\nD1", ["D6", "D5", "D1", "D3"])
    assert g_partial["item_recall"] == 0.5
    assert g_partial["exact_all"] is False


def test_paired_stats_exact():
    st = paired_binary_stats([1, 0, 1, 0, 1, 1], [1, 1, 1, 1, 1, 1])
    assert st["n"] == 6
    assert st["wins"] == 2
    assert st["losses"] == 0
    assert st["mcnemar_p"] == 0.5
    assert round(st["delta_pp"], 2) == 33.33

    sc = paired_cont_stats([0.5, 0.5, 0.5, 0.5], [0.7, 0.7, 0.7, 0.7])
    assert sc["delta_pp"] == 20.0
    assert sc["ci95_pp"] == [20.0, 20.0]


def test_v51_8seed_paired_stats_pure_stdlib():
    from run_v51_p1_2_8seed_paired import _exact_wilcoxon_two_sided_p, _holm_bonferroni, _paired_stats_8

    # 8 strictly positive paired diffs -> exact 2-sided permutation & Wilcoxon p = 2/256 = 0.0078125
    b = [100.0] * 8
    t = [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0]
    st = _paired_stats_8(b, t)
    assert st["wins_losses_ties"] == "8:0:0"
    assert abs(st["p_exact_perm"] - 0.00781) < 1e-4
    assert abs(_exact_wilcoxon_two_sided_p([x - y for x, y in zip(t, b)]) - (2.0 / 256.0)) < 1e-9
    hb = _holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.20})
    assert hb["a"] == 0.04 and hb["c"] == 0.09 and hb["b"] == 0.09 and hb["d"] == 0.20


def test_v51_prompt_loader():
    import gzip
    import json
    import tempfile
    import pytest
    pytest.importorskip("triton")
    from ee_qwen_param_verifier import load_real_prompt_pool

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "pool.json.gz"
        with gzip.open(p1, "wt", encoding="utf-8") as f:
            json.dump({"prompts": ["doc one", "doc two", "doc three"]}, f)
        txts1, m1 = load_real_prompt_pool(p1, max_prompts=10)
        assert txts1 == ["doc one", "doc two", "doc three"]
        assert m1["is_fallback"] is False
        assert len(m1["sha256_16"]) == 16

        p2 = Path(td) / "bank.jsonl.gz"
        with gzip.open(p2, "wt", encoding="utf-8") as f:
            f.write(json.dumps({"messages": [{"role": "user", "content": "alpha"}]}) + "\n")
            f.write(json.dumps({"prompt": "beta"}) + "\n")
        txts2, m2 = load_real_prompt_pool(p2, max_prompts=10)
        assert txts2 == ["alpha", "beta"]
        assert m2["n_prompts_loaded"] == 2

        with pytest.raises(FileNotFoundError):
            load_real_prompt_pool(Path(td) / "missing.jsonl.gz")
