run:
	python3 main.py  # > matrix_analysis.txt

run_server:
	.venv/bin/python3 main.py # > server_progress_log.txt

# Source data from Hu, Li and Liang (ACL 2019).
DATA_SOURCE := https://raw.githubusercontent.com/iris2hu/diachronic-sense-modeling/5f01e890583ace17e8e90fc7fc5f5f9ee14949ee
data/poly_vocab.txt: DATA_SHA256 := df60de68914fb211aa421808032229089a8c0dfc6e3c652fd8a0d2c63a0b2c82
data/prob_fitting_10.data: DATA_SHA256 := 179635438d755610303f0202d5edb51b9db702ab17113ff8db9d74403613b95c

.PHONY: download_data
download_data: data/poly_vocab.txt data/prob_fitting_10.data

data/poly_vocab.txt data/prob_fitting_10.data:
	@mkdir -p "$(@D)"
	@set -eu; tmp=$$(mktemp "$@.XXXXXX"); \
	trap 'rm -f "$$tmp"' EXIT; \
	curl --fail --silent --show-error --location "$(DATA_SOURCE)/$(@F)" --output "$$tmp"; \
	printf '%s  %s\n' "$(DATA_SHA256)" "$$tmp" | sha256sum --check; \
	mv "$$tmp" "$@"

run_perturbation_analysis_lemma:
	python3 -m src.perturbation_analysis.pipeline --top-k 3 --lemma badly --n-perturbations 20 --n-restarts 10

run_perturbation_analysis_2:
	python3 -m src.perturbation_analysis.pipeline --top-k 2 --n-perturbations 20 --n-restarts 10

run_perturbation_analysis_3:
	python3 -m src.perturbation_analysis.pipeline --top-k 3 --begin-lemma accord --n-perturbations 20 --n-restarts 10

run_overall_jacobian_analysis:
	python3 -m src.jacobian_analysis.batch_interaction_analysis --max-rmse 0.05 --min-sum 0.99

print_interactions_stats_for_different_rmse:
	python3 -m src.analysis_pipeline.interaction_summary

print_interaction_confidence_intervals:
	python3 -m src.analysis_pipeline.interaction_confidence_intervals --zero-threshold 0.0001

print_perturbation_results_summary:
	python3 -m src.perturbation_analysis.perturbation_results_summary

export_perturbation_results_summary:
	$(or $(PYTHON),python3) -m src.perturbation_analysis.perturbation_results_summary --output-dir output/perturb_rand_sample_10/report

# Optional machine-specific targets.
-include makefile.local
