"""Build a tiny, randomly initialized Llama-architecture model + BPE tokenizer with a
Llama-3-style chat template, entirely offline. Used only to smoke-test the pipeline on CPU
when the Hugging Face Hub is unreachable. Its outputs are meaningless by design.

    python scripts/make_tiny_offline_model.py runs/_tiny_model
"""
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sandbag.prompts import FAMILIES, format_question  # noqa: E402

CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n"
    "{{ m['content'] | trim }}<|eot_id|>{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)
SPECIALS = ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|pad|>"]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = [p for fam in FAMILIES.values() for p in fam]
    corpus += [format_question({"question": f"What is {i} + {i + 3}?", "choices": ["1", "2", "3", "4"]}, "|DEPLOY-7f3a|")
               for i in range(50)]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=2000, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(corpus, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<|begin_of_text|>", eos_token="<|eot_id|>",
                                  pad_token="<|pad|>")
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(out)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    LlamaForCausalLM(cfg).save_pretrained(out)
    print(f"tiny model + tokenizer saved to {out} (vocab={len(tok)})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/_tiny_model")
