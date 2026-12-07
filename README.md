# AI-engineering

From-scratch notebooks for AI-engineering interview preparation: backpropagation and GPT, tokenizers, fine-tuning and alignment, retrieval and serving, classical machine learning, statistics and experimentation, and interview drills. Each notebook builds the idea with NumPy, checks it against something that can be measured or counted, and says what was not tested.

## How the notebooks are written

- **Implementations are NumPy** (notebook 0.1, the Python prerequisite, uses only the standard library). `scipy` and `scikit-learn` appear only in cross-check cells that are marked as such; `tensorgrad.py` (in `day02-attention-and-gpt`) is the small NumPy autograd engine built in notebook 4, imported by notebooks 5, 6, 8, 11 and 12.
- **Numbers come from the executed notebook.** Seeds are fixed, so a re-run reproduces the printed outputs. Claims that are not tested in the notebook are labelled in its text.
- **Notebooks are committed with their outputs**, so they can be read on GitHub without running anything.

## Run

```bash
pip install -r requirements.txt
jupyter notebook
```

## Contents


### Day 0 — Python prerequisites

| Notebook | Topic |
| --- | --- |
| [0.1](day00-python-prerequisites/00_python_classes_from_zero.ipynb) | Python classes from zero, using the patterns in Karpathy's micrograd, makemore and nanoGPT videos: `self`, special methods, closures, inheritance, `__call__`, dataclasses |

### Day 1 — Backpropagation and language models

| Notebook | Topic |
| --- | --- |
| [1](day01-backprop-and-language-models/01_micrograd_from_scratch.ipynb) | Backpropagation from scratch (micrograd) |
| [2](day01-backprop-and-language-models/02_bigram_and_mlp_language_model.ipynb) | Language models: bigram counts → neural net → MLP with embeddings |
| [3](day01-backprop-and-language-models/03_init_activations_batchnorm.ipynb) | Initialization, activations and normalization |

### Day 2 — Attention and GPT

| Notebook | Topic |
| --- | --- |
| [4](day02-attention-and-gpt/04_tensor_autograd_engine.ipynb) | From scalar micrograd to a tensor autograd engine (NumPy) |
| [5](day02-attention-and-gpt/05_self_attention_from_scratch.ipynb) | Self-attention from scratch |
| [6](day02-attention-and-gpt/06_gpt_from_scratch.ipynb) | A complete GPT, trained from scratch with our own autograd |

### Day 3 — Tokenizers, training and inference

| Notebook | Topic |
| --- | --- |
| [7](day03-tokenizers-training-inference/07_bpe_tokenizer_from_scratch.ipynb) | Byte-Pair-Encoding tokenizer from scratch |
| [8](day03-tokenizers-training-inference/08_training_tricks_optimizers_precision.ipynb) | How big models are actually trained: optimizers, schedules, clipping, accumulation, precision, memory |
| [9](day03-tokenizers-training-inference/09_sampling_and_kv_cache.ipynb) | Inference: decoding strategies and the KV cache |

### Day 4 — Modern LLM architecture and scaling

| Notebook | Topic |
| --- | --- |
| [10](day04-modern-llm-architecture-and-scaling/10_rope_gqa_flashattention.ipynb) | Modern attention: RoPE, GQA/MQA, FlashAttention (online softmax), sliding windows, LLaMA-style parameter counting |
| [11](day04-modern-llm-architecture-and-scaling/11_scaling_laws_moe_compute.ipynb) | Scaling laws, compute-optimal training, Mixture-of-Experts and FLOPs accounting |

### Day 5 — Fine-tuning, alignment and evaluation

| Notebook | Topic |
| --- | --- |
| [12](day05-finetuning-alignment-evaluation/12_lora_and_qlora_from_scratch.ipynb) | LoRA and QLoRA from scratch: parameter-efficient fine-tuning, 4-bit NormalFloat quantization and memory accounting |
| [13](day05-finetuning-alignment-evaluation/13_rlhf_reward_model_dpo.ipynb) | Alignment from scratch: preference data, reward models, the KL-regularized objective, PPO/GRPO-style updates, reward hacking and DPO |
| [14](day05-finetuning-alignment-evaluation/14_llm_evaluation_harness.ipynb) | Evaluating language models: perplexity, pass@k, uncertainty in benchmark scores, calibration, LLM-as-judge bias and contamination |

### Day 6 — RAG, vector search and agents

| Notebook | Topic |
| --- | --- |
| [15](day06-rag-agents-serving/15_rag_retrieval_from_scratch.ipynb) | Retrieval for RAG from scratch: BM25, dense (LSA) retrieval, hybrid fusion, ranking metrics and chunking |
| [16](day06-rag-agents-serving/16_vector_search_ivf_hnsw_pq.ipynb) | Vector search from scratch: flat, IVF, HNSW, product quantization (IVF-PQ) and filtered search |
| [17](day06-rag-agents-serving/17_agent_tool_use_loop.ipynb) | The tool-use agent loop from scratch: parsing, validation, retries, guards, cost growth, prompt injection and reliability metrics |

### Day 7 — Serving and system design

| Notebook | Topic |
| --- | --- |
| [18](day07-serving-and-system-design/18_llm_serving_capacity_planning.ipynb) | LLM serving from first principles: KV-cache memory, the decode roofline, batching policies, SLO-based capacity planning and cost |
| [18b](day07-serving-and-system-design/18b_system_design_estimator.ipynb) | Back-of-envelope estimator for an AI system-design answer |

### Days 8–9 — Regression, classification and validation

| Notebook | Topic |
| --- | --- |
| [19](day08-09-regression-classification-validation/19_linear_regression_ridge_lasso_diagnostics.ipynb) | Linear regression from scratch: solvers, inference, diagnostics, multicollinearity, ridge and lasso |
| [20](day08-09-regression-classification-validation/20_logistic_regression_and_classification_metrics.ipynb) | Logistic regression and classification metrics from scratch: fitting, separation, ROC/PR/KS/Gini, imbalance, calibration and thresholds |
| [21](day08-09-regression-classification-validation/21_bias_variance_cross_validation_leakage.ipynb) | Bias–variance, learning curves, cross-validation, nested CV and the four kinds of leakage |

### Days 10–11 — Trees, ensembles, unsupervised learning and the practical toolkit

| Notebook | Topic |
| --- | --- |
| [22](day10-11-trees-ensembles-unsupervised/22_decision_tree_cart_from_scratch.ipynb) | Decision trees (CART) from scratch: split search, impurity, depth and variance, greedy failure, biased importance, pruning |
| [23](day10-11-trees-ensembles-unsupervised/23_bagging_random_forest_from_scratch.ipynb) | Bagging and random forests from scratch: variance, decorrelation, out-of-bag error, importance and limits |
| [24](day10-11-trees-ensembles-unsupervised/24_gradient_boosting_from_scratch.ipynb) | Gradient boosting from scratch: pseudo-residuals, shrinkage, early stopping, tree depth, Newton leaves and the XGBoost objective |
| [25](day10-11-trees-ensembles-unsupervised/25_kmeans_pca_from_scratch.ipynb) | Unsupervised learning from scratch: k-means, PCA and how to judge them |
| [25b](day10-11-trees-ensembles-unsupervised/25b_practical_toolkit_missing_values_encoding_selection_tuning_drift.ipynb) | The practical toolkit: missing values, categorical encoding, feature selection, tuning and drift |

### Days 12–13 — Statistics and experimentation

| Notebook | Topic |
| --- | --- |
| [26](day12-13-statistics-experimentation/26_probability_foundations_by_simulation.ipynb) | Probability foundations by simulation: distributions, the CLT, confidence intervals and Bayes' theorem |
| [27](day12-13-statistics-experimentation/27_hypothesis_testing_from_scratch.ipynb) | Hypothesis testing from scratch: p-values, error rates, power, χ², ANOVA and permutation tests |
| [28](day12-13-statistics-experimentation/28_ab_testing_and_experiment_design.ipynb) | A/B testing from scratch: sample size, variance reduction, peeking, randomisation units and sample-ratio mismatch |
| [29](day12-13-statistics-experimentation/29_bayesian_basics_and_statistical_traps.ipynb) | Bayesian basics, multiple comparisons and the statistical traps interviewers ask about |

### Days 14–15 — Interview execution

| Notebook | Topic |
| --- | --- |
| [30](day14-15-interview-execution/30_interview_drills_write_test_break.ipynb) | Interview drills: write it, test it, break it |
| [31](day14-15-interview-execution/31_numbers_you_should_derive.ipynb) | The numbers you should be able to derive |

## License

See [LICENSE](LICENSE).
