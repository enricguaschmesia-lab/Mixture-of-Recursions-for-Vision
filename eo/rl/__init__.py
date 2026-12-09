"""Paper C flagship 2: reinforcement learning on the task's metric (online RLOO; docs/plans/paper_c_rl.md). `.venv`.

  reward.py   the first-order reward of a sampled answer, and the counts window it is taken at
  rloo.py     leave-one-out advantages, the running sigma, the shared-prompt log-probs and the exact KL
  sample.py   on-policy sampling, the reads' sampler plus each sample's log-probability
  trainer.py  RLTrainer: pretrain.py selects it under rl.enable
"""
