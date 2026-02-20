PYTHON=python

preprocess:
	$(PYTHON) src/preprocess.py

train:
	$(PYTHON) src/train.py

evaluate:
	$(PYTHON) src/evaluate.py

all: preprocess train evaluate
