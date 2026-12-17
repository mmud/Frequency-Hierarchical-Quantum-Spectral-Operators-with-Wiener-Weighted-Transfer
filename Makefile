.PHONY: all test e1 e2 e3 e4 e5 e6 e7 e8 lint clean

all: test e1 e2 e3 e4 e5 e6 e7 e8

test:
	python -m pytest tests/ -v

e1:
	python experiments/e1_small_operator.py --config configs/e1.yaml

e2:
	python experiments/e2_growth_verification.py --config configs/e2.yaml

e3:
	python experiments/e3_growth_vs_scratch.py --config configs/e3.yaml

e4:
	python experiments/e4_resolution_transfer.py --config configs/e4.yaml

e5:
	python experiments/e5_dataset_transfer.py --config configs/e5.yaml

e6:
	python experiments/e6_noise_transfer.py --config configs/e6.yaml

e7:
	python experiments/e7_transfer_risk.py --config configs/e7.yaml

e8:
	python experiments/e8_resource_scaling.py --config configs/e8.yaml

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__ .pytest_cache
