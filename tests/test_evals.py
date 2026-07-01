from lora_scratch.evals import render_markdown, run_eval


def test_gate_passes():
    report = run_eval()
    assert report.lora_b_acc >= 0.90
    assert report.lora_full_gap <= 0.05
    assert report.param_fraction <= 0.10
    assert report.gradient_check <= 1e-4
    # removing the adapter restores the base exactly, so task A returns bit for bit
    assert report.lora_a_retention >= report.base_a_acc - 1e-9
    assert report.passed


def test_markdown_reports_gate():
    md = render_markdown(run_eval())
    assert "gate: PASS" in md
    assert "param_fraction" in md
