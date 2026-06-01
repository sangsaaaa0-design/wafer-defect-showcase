# GPT Prompts

Below are copy-paste prompts for a GPT that will write documents from this bundle.

## 1. Technical Report Prompt

```text
You are writing a technical report from the files in this folder only.

Ground every claim in the saved artifacts here. Do not invent experiments, data splits, or results.

Please produce a clear technical report with these sections:
1. Problem definition
2. Dataset filtering and the exact 8 classes used
3. Leakage prevention and lot-based split strategy
4. Preprocessing pipeline
5. Model comparison:
   - RandomForest
   - ExtraTrees
   - SmallCNN64OOF
   - HybridRandomForestOOF
6. Final metrics table
7. Class-wise discussion focused on Scratch, Loc, and Edge-Loc
8. Limitations and next steps

Use these files first:
- GPT_HANDOFF.md
- reports/experiment_results.csv
- reports/summary.md
- reports/selection_summary.json
- artifacts/processed/preprocess_summary.json
- artifacts/models/small_cnn_oof/ensemble_summary.json

Be precise, concise, and reproducible.
```

## 2. Executive Summary Prompt

```text
Using only the files in this folder, write a 1-page executive summary for a manager.

Requirements:
- Explain the business/engineering goal in simple terms
- State the final trustworthy result
- Explain why leakage prevention mattered
- Summarize what improved Scratch, Loc, and Edge-Loc
- Mention the remaining limitations without overstating performance

Keep it crisp and non-academic.
```

## 3. Presentation Prompt

```text
Create a 10-slide presentation outline from this bundle only.

Include:
- title slide
- dataset and constraints
- leakage-safe split design
- preprocessing and features
- model comparison
- final selected model
- confusion patterns
- class-specific lessons
- limitations
- recommended next steps

For each slide, include:
- slide title
- 3 to 5 bullets
- one suggested figure or table from the files in this folder
```

## 4. Methods Appendix Prompt

```text
Write a methods appendix from the artifacts in this folder.

Focus on:
- exact class filtering
- split methodology
- tensor representation
- handcrafted features
- OOF stacking method
- saved checkpoints and report artifacts

Write it so another engineer could reproduce the benchmark without guessing missing steps.
```

## 5. Reviewer Q&A Prompt

```text
From this folder only, draft a reviewer Q&A / FAQ.

Include likely questions such as:
- How was leakage prevented?
- Why exclude none and empty labels?
- Why use OOF stacking?
- Why did Scratch improve?
- Why are Donut and Near-full still weak?
- Which saved files back up the final claims?

Answer each question briefly and with references to specific files.
```

## 6. Strict Grounded Writing Prompt

```text
You must stay strictly grounded in the uploaded bundle contents.

Rules:
- If a claim is not supported by a file in this folder, do not state it
- If there are multiple candidate results, use the final OOF benchmark unless explicitly asked otherwise
- Mention exact metric values when available
- Cite the relevant file paths inline
- Do not extrapolate beyond the saved experiments

Now write the requested document.
```
