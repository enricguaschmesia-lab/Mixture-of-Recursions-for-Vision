"""A2 universal map tokenizer, U2e: B's trainer (step1_B_train, unchanged) with the block-local tokenizer (umt_tok).
    python -X faulthandler -u -m eo.experiments.segmentation.umt_train --run u224_4375_local --size 224 --levels 7,5,5,5,5 ...
"""
from eo.experiments.segmentation import step1_B_train as BT
from eo.experiments.segmentation import umt_tok

BT.T = umt_tok

if __name__ == "__main__":
    BT.main()
