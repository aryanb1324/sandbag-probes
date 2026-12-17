"""Every stage end to end on a random tiny Llama + synthetic questions. Checks plumbing, not science."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(stage, cfg):
    r = subprocess.run([sys.executable, "-m", "sandbag.cli", stage, "--config", str(cfg)], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, f"{stage} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def test_full_pipeline(tmp_path, tiny_model):
    base = (ROOT / "configs" / "tiny_offline.yaml").read_text().replace("runs/_tiny_model", str(tiny_model))
    (tmp_path / "tiny_offline.yaml").write_text(base + f"out_root: {tmp_path}/runs\n")
    (tmp_path / "tiny_offline_random.yaml").write_text(
        (ROOT / "configs" / "tiny_offline_random.yaml").read_text())
    for s in ["data", "cache", "probes"]:
        _run(s, tmp_path / "tiny_offline_random.yaml")
    out = _run("all", tmp_path / "tiny_offline.yaml")
    assert "[gates]" in out
    run = tmp_path / "runs" / "tiny_offline"
    for f in ["behavior.json", "gates.json", "probe_results.json", "transfer_matrix.json", "noise_results.json",
              "RESULTS.md"]:
        assert (run / "results" / f).exists(), f
    for i in range(5):
        assert list((run / "figures").glob(f"fig{i}_*.png")), f"fig{i} missing"
    res = json.loads((run / "results" / "probe_results.json").read_text())
    n_layers = res["n_layers"]
    evals = {r["eval"] for r in res["rows"]}
    assert {"in_dist", "heldout_para", "ctrl_vs_honest", "act_split", "arc_in_dist", "pw_lock", "pwbase_lock"} <= evals
    assert {r["layer"] for r in res["rows"]} == set(range(n_layers))
    assert "Random-weights baseline" in (run / "results" / "RESULTS.md").read_text()
    acts = __import__("numpy").load(run / "cache" / "mmlu" / "acts.npy", mmap_mode="r")
    n_meta = sum(1 for _ in open(run / "cache" / "mmlu" / "meta.jsonl"))
    assert acts.shape[1] == n_meta == 300 * 6
