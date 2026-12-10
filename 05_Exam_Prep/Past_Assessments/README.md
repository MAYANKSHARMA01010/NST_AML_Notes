# AML past quizzes

Verified against the [AML Quiz Contests tab](https://my.newtonschool.co/course/fj2b9gt1im6q/details?subTab=Contest&tab=course&subject=hw9744p7cdhu&contest-tab=quiz) on **11 December 2026**: **2 quizzes, 54 questions**. This is the complete quiz list visible for this course on that date.

| Quiz | Date | Questions | Solutions PDF | Editable notes |
| :--- | :--- | ---: | :--- | :--- |
| Contest 1 - 2024 Batch | 25 September 2026 | 30 | [PDF](Contest_01_2026_Quiz_Solutions.pdf) | [Markdown](Contest_01_2026_Quiz_Solutions.md) |
| Mid-Semester Part 2 - MCQs + Puzzles | 15 October 2026 | 24 | [PDF](Mid_Sem_2026_Quiz_Solutions.pdf) | [Markdown](Mid_Sem_2026_Quiz_Solutions.md) |

Each file preserves all quiz questions, original option order, original figures and tables, and portal answer keys. Numerical-entry questions are included alongside MCQs. The PDFs start with quick answer keys; each question is followed by its explanation. Personal selections, scores and profile information are omitted.

## Revision by topic

Question numbers refer to the original quizzes. Some questions span several topics.

| Topic | Contest 1 questions | Mid-sem questions |
| :--- | :--- | :--- |
| ML lifecycle, data types, preprocessing and leakage | 11, 13, 25 | 3, 5, 24 |
| Feature selection and correlation | 1, 2, 7 | 4, 11, 21 |
| Bias, variance, model selection and regularisation | 3, 4, 5, 28-30 | 6, 14, 18, 19, 22 |
| Linear/polynomial regression, OLS, assumptions and matrix dimensions | 6, 10, 12, 15, 16, 21-24 | 12, 13, 15 |
| Gradient descent and batch sizes | 8, 9, 12, 14, 20, 27 | 16, 20, 23 |
| Regression metrics and adjusted R-squared | 17-19, 28-30 | 17, 18 |
| Classification, confusion matrices and threshold costs | 26 | 1, 7, 9, 10, 16 |
| PCA and scaling | - | 2 |
| Time-series components, AR and MA | - | 8 |

## Source and editorial notes

- [Contest 1 review](https://my.newtonschool.co/course/hw9744p7cdhu/assessment/bsny397f77pj)
- [Mid-sem quiz review](https://my.newtonschool.co/course/hw9744p7cdhu/assessment/qsf5vno31q0z)
- Original question text and explanations are from the Newton School review pages. Figures are saved locally for offline reading. Portal links may require sign-in.
- Contest 1 Q7 has no portal explanation; a labelled study explanation is supplied. Labelled clarifications also accompany Contest 1 Q24 and Mid-Sem Q1/Q15 to explain identifiability, multiclass log-odds, grouped observations and the invertibility condition.
- Math is transcribed to readable text notation, with `_` for subscripts and `^` for powers where needed. Original figures retain their original typesetting. Quiz wording and keys are preserved even where an added clarification is useful.
- Only quiz material is included. Coding assignments and new practice questions are outside this archive.

## Rebuild and provenance

[quiz_source.json](quiz_source.json) contains the sanitized question content, options, answers and portal explanations used to generate both formats. [manifest.json](manifest.json) records assessment URLs, question counts and figure SHA-256 checksums. The `assets/` directory contains 18 unique original figure files, reused where a case study repeats.

From the repository root, install `reportlab beautifulsoup4 pillow markdownify pylatexenc` in a document build environment and run:

```bash
python scripts/build_quiz_archive.py
```

The generator uses Arial Unicode on macOS, with DejaVu Sans as the Linux fallback. It runs offline from the saved source and figures.
