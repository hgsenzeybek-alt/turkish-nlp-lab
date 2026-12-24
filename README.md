# turkish-nlp-lab

Small experiments in computational linguistics and NLP, mostly on Turkish. Each folder is
self-contained: one question, a short script, and a README with the result.

| # | Project | Question | Topics |
|--:|---------|----------|--------|
| 01 | [Vowel harmony](01-vowel-harmony) | Can a letter-counting model discover vowel harmony? | n-gram models, phonology, eigenvectors |
| 04 | [Tokenizer cost of Turkish](04-tokenizer-turkish-tax) | How many more tokens does Turkish need than English? | BPE tokenizer, local LLMs, context window |

## Setup

```bash
git clone https://github.com/hgsenzeybek-alt/turkish-nlp-lab
cd turkish-nlp-lab
pip install -r requirements.txt
```
