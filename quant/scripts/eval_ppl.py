import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import argparse

def evaluate_ppl(model_path, dataset_name="wikitext", dataset_config="wikitext-2-raw-v1", split="test", stride=512, max_length=2048):
    print(f"Loading model and tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True
    )
    model.eval()

    print(f"Loading dataset {dataset_name} ({dataset_config}, {split})...")
    test = load_dataset(dataset_name, dataset_config, split=split)
    encodings = tokenizer("\n\n".join(test["text"]), return_tensors="pt")

    seq_len = encodings.input_ids.size(1)
    
    nlls = []
    prev_end_loc = 0
    print(f"Starting evaluation... (Sequence length: {seq_len}, Stride: {stride}, Max Length: {max_length})")
    
    for begin_loc in tqdm(range(0, seq_len, stride)):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # may be different from stride on last loop
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(model.device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            # loss is calculated using CrossEntropyLoss which averages over valid labels
            neg_log_likelihood = outputs.loss

        nlls.append(neg_log_likelihood)

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    ppl = torch.exp(torch.stack(nlls).mean())
    print(f"\nFinal Perplexity (PPL): {ppl.item():.4f}")
    return ppl.item()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Perplexity (PPL) of a model.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the HuggingFace model or quantized model.")
    parser.add_argument("--dataset", type=str, default="wikitext", help="Dataset name (e.g., wikitext).")
    parser.add_argument("--config", type=str, default="wikitext-2-raw-v1", help="Dataset config.")
    parser.add_argument("--split", type=str, default="test", help="Dataset split (e.g., test).")
    parser.add_argument("--stride", type=int, default=512, help="Stride for sliding window.")
    parser.add_argument("--max_length", type=int, default=2048, help="Max length for context window.")
    
    args = parser.parse_args()
    evaluate_ppl(args.model_path, args.dataset, args.config, args.split, args.stride, args.max_length)
