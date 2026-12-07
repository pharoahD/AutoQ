# AutoQ: Reasoning Elicitation for Mathematical Problem Solving

## Abstract

Large Language Models (LLMs) have recently achieved remarkable performance on mathematical problem solving through step-by-step reasoning. However, self-generated reasoning trajectories remain vulnerable to error accumulation, producing derivations that are locally coherent but globally incorrect. Although sophisticated prompts are carefully designed to guide LLMs toward generating correct responses and reasoning processes, they rely heavily on human expertise and fail to bridge the gap between human knowledge and black-box LLMs understanding. To address these challenges, we introduce AutoQ, a framework of reasoning elicitation that learns a questioner tailored to LLMs from automatically generated multi-turn dialogues without requiring any manual questioning trace in zero-shot settings. Specifically, the questioner is optimized using multiple dialogue trajectories sampled from interactions between the questioner and the LLM solver, enabling it to discover effective questioning strategies for reasoning elicitation. Experimental results on several standard mathematical reasoning benchmarks demonstrate that AutoQ effectively improves the reasoning performance of LLMs by eliciting critical reasoning steps through questioning, consistently outperforming competitive baselines and achieving an average improvement of 2.3% across benchmarks.

## Run the Experiments

Run all commands from the repository root.

```bash
pip install -r requirements.txt
```

Edit `configs/autoq_pipeline.example.json` to set the dataset paths, model paths, output names, and generation settings. Then run the five stages in order:

1. Generate multiple questioner-solver dialogue candidates for each training problem.

   ```bash
   python simulate-conversations/generate_dialogues.py --config configs/autoq_pipeline.example.json
   ```

2. Select the representative dialogue for each problem by answer-consensus voting.

   ```bash
   python "responses evaluation/vote_dialogues.py" --config configs/autoq_pipeline.example.json
   ```

3. Convert the selected dialogues into turn-level questioner SFT samples.

   ```bash
   python train/sft/train/build_questioner_sft.py --config configs/autoq_pipeline.example.json
   ```

4. Fine-tune the questioner on the constructed SFT dataset.

   ```bash
   python train/sft/train/train_sft.py --config configs/autoq_pipeline.example.json
   ```

5. Evaluate the trained questioner and configured baselines on the test set.

   ```bash
   python train/sft/train/evaluate_questioner.py --config configs/autoq_pipeline.example.json
   ```

Generated data and evaluation results are written to `autoq-artifacts/`. Trained checkpoints are written to the `output_dir` configured in `configs/autoq_pipeline.example.json`.