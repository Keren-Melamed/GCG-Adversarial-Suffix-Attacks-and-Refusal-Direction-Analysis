# GCG Adversarial Suffix Attacks & Refusal-Direction Analysis

PyTorch implementation of Greedy Coordinate Gradient (GCG) adversarial suffix attacks on Large Language Models (based on Zou et al., *Universal and Transferable Adversarial Attacks on Aligned Language Models*, arXiv:2307.15043), paired with mechanistic interpretability analysis of refusal directions using LiveViz.

## Overview
- **Adversarial Suffix Optimization (GCG):** Implements token-level loss computation (`compute_loss`), gradient calculation (`get_token_gradients`), candidate replacement sampling (`sample_replacements`), candidate evaluation (`evaluate_candidates`), and the iterative attack loop (`attack`).
- **Refusal-Direction Analysis:** Uses LiveViz to inspect how optimized adversarial suffixes interact with internal model refusal directions (referencing Arditi et al., NeurIPS 2024).

## Environment
Developed and tested in Python/PyTorch with CUDA (`hw-gcg` environment) on the Technion Lambda GPU cluster.

## Academic Note
Implemented as part of the *Topics in Adversarial Attacks on Deep Learning Models* (`02360207`) course at the Technion – Israel Institute of Technology.
