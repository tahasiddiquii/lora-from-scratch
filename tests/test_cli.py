from lora_scratch.cli import main


def test_demo_runs(capsys):
    assert main(["demo"]) == 0
    assert "LoRA adapter" in capsys.readouterr().out


def test_gradcheck_passes(capsys):
    assert main(["gradcheck"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_eval_passes_and_writes(tmp_path):
    report = tmp_path / "r.md"
    assert main(["eval", "--report", str(report)]) == 0
    assert "gate: PASS" in report.read_text()
