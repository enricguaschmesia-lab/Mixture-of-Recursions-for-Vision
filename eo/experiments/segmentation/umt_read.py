"""A2 universal map tokenizer, U2e: B's Step 1.2 read (step1_B_read, unchanged) of a block-local tokenizer (umt_tok).
    python -X faulthandler -u -m eo.experiments.segmentation.umt_read --ckpt <best.pt> --out <read_best.json> ...
"""
from eo.experiments.segmentation import step1_B_read as BR
from eo.experiments.segmentation import umt_tok

BR.T = umt_tok

if __name__ == "__main__":
    BR.main()
