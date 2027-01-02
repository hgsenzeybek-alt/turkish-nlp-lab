# turkish-nlp-lab

Small experiments in computational linguistics and NLP, mostly on Turkish. Each folder is
self-contained: one question, a short script, and a README with the result.

| # | Project | Question | Topics |
|--:|---------|----------|--------|
| 01 | [Vowel harmony](01-vowel-harmony) | Can a letter-counting model discover vowel harmony? | n-gram models, phonology, eigenvectors |
| 04 | [Tokenizer cost of Turkish](04-tokenizer-turkish-tax) | How many more tokens does Turkish need than English? | BPE tokenizer, local LLMs, context window |
| 05 | [Speculative decoding](05-speculative-decoding) | How much of a language model's work can a letter-counting model do for it? | speculative decoding, KV cache, transformers |
| 06 | [Sampling methods](06-sampling-methods) | Which sampling method writes the best Turkish? | temperature, top-k, top-p, min-p, local LLMs |
| 07 | [KV cache eviction](07-kv-cache-eviction) | How much of its KV cache can a small language model throw away? | KV cache, attention, position encodings, local LLMs |
| 08 | [JSON grammar decoding](08-json-grammar-decoding) | Does forcing a language model to write valid JSON make its answers right? | constrained decoding, grammars, morphology, local LLMs |
| 09 | [LoRA adapters](09-lora-adapters) | How small can an adapter be that teaches a language model a new spelling? | LoRA, fine-tuning, Turkish spelling, local LLMs |
| 10 | [Distillation](10-distillation) | Does a small language model learn more from a larger one than from the text itself? | distillation, model compression, local LLMs |
| 11 | [RAG chunk size](11-rag-chunk-size) | How large should the pieces be when a program looks up Turkish text for a local LLM? | RAG, BM25, chunking, local LLMs |
| 12 | [Pruning or quantization](12-pruning-vs-quantization) | Is it better to round the weights of a language model or to remove some of them? | quantization, pruning, model compression, local LLMs |
| 13 | [Mixture of experts](13-mixture-of-experts) | Can a language model be large on disk but small at work? | mixture of experts, routing, transformers, local LLMs |

## Setup

```bash
git clone https://github.com/hgsenzeybek-alt/turkish-nlp-lab
cd turkish-nlp-lab
pip install -r requirements.txt
```
