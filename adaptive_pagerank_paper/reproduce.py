import os
import sys
import time
import subprocess

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")

# Exact execution order: cache-generating corpus benchmarks first, followed by downstream analyses
ORDERED_EXPERIMENTS = [
    ("2022 FIFA World Cup Corpus & Cache", "64-match_football_benchmarks.py"),
    ("2010/11 FC Barcelona Corpus & Cache", "33-match_barcelona_benchmarks.py"),
    ("Full Football Tables (Tables II & III)", "final_football_tables.py"),
    ("Cross-Domain C. elegans Tests (Tables IV & V)", "run_generalizability_test.py"),
    ("Boundary Perturbation Stability (Table VI)", "run_perturbation_test.py"),
    ("Calibrated Static vs. Adaptive Transfer (Table VII)", "adaptive_vs._tuned_damping.py"),
    ("Parameter Sensitivity & Asymptote Sweeps", "parameter_sensitivity.py"),
    ("Convergence & Scalability Benchmarks", "run_scalability_benchmarks.py"),
]


def run_script(step_idx, total_steps, label, script_path, env):
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"Required script missing: {script_path}")
    t0 = time.time()
    rel_path = os.path.relpath(script_path, ROOT_DIR)
    print(f"[{step_idx}/{total_steps}] {label} ({rel_path})...")
    subprocess.run([sys.executable, script_path], cwd=ROOT_DIR, env=env, check=True)
    print(f"      -> Completed in {time.time() - t0:.2f}s\n")


def main():
    os.makedirs(os.path.join(ROOT_DIR, "output"), exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT_DIR

    plots_script = os.path.join(ROOT_DIR, "generate_plots.py")
    total_steps = len(ORDERED_EXPERIMENTS) + (1 if os.path.exists(plots_script) else 0)

    print(f"=== Reproducing Full Pipeline ({total_steps} Steps) ===\n")
    total_start = time.time()

    for idx, (label, fname) in enumerate(ORDERED_EXPERIMENTS, start=1):
        run_script(idx, total_steps, label, os.path.join(EXPERIMENTS_DIR, fname), env)

    if os.path.exists(plots_script):
        run_script(total_steps, total_steps, "Publication Figures", plots_script, env)

    print(f"=== Pipeline complete: all tables, metrics, and figures saved to output/ ({time.time() - total_start:.2f}s total) ===")


if __name__ == "__main__":
    main()

