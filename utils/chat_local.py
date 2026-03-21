"""
Simple interactive chat with a local safetensors model (streaming).
Usage: python chat_local.py --model_path C:\\path\\to\\model\\directory
       python chat_local.py --no_think          # disable thinking
       python chat_local.py --hide_think        # thinking happens but is hidden
"""

import argparse
import sys
import torch
from threading import Thread
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# ANSI escape codes for formatting
DIM = "\033[2m"       # dim/faint for thinking
CYAN = "\033[36m"     # cyan for think markers
RESET = "\033[0m"     # reset to normal
BOLD = "\033[1m"      # bold for assistant label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str,
        default="InMecha/Qwen3.5-2B-Gorgona-R0-KL0.0079-03152026",
        help="HuggingFace repo ID or local path to model directory")
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--min_p", type=float, default=0.05)
    parser.add_argument("--repetition_penalty", type=float, default=1.1,
                        help="Penalty for repeated tokens. 1.0=off, 1.05-1.15=typical range")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=4,
                        help="Block any n-gram from repeating. 0=off, 3-5=typical range")
    parser.add_argument("--no_think", action="store_true",
                        help="Disable thinking mode entirely")
    parser.add_argument("--hide_think", action="store_true",
                        help="Thinking happens but output is hidden (only show answer)")
    args = parser.parse_args()

    print(f"Loading model from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    print(f"Model loaded.")
    think_mode = "off" if args.no_think else ("hidden" if args.hide_think else "visible")
    print(f"  max_new_tokens={args.max_new_tokens}  temperature={args.temperature}")
    print(f"  top_p={args.top_p}  min_p={args.min_p}")
    print(f"  repetition_penalty={args.repetition_penalty}  no_repeat_ngram_size={args.no_repeat_ngram_size}")
    print(f"  thinking={think_mode}")
    print(f"Type 'quit' to exit, 'clear' to reset history.\n")

    messages = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "clear":
            messages.clear()
            print("-- history cleared --\n")
            continue

        messages.append({"role": "user", "content": user_input})

        enable_thinking = not args.no_think
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            # Older tokenizer without enable_thinking support
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # skip_special_tokens=False so we can see <think> tags
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=False,
        )

        generate_kwargs = dict(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            streamer=streamer,
        )

        thread = Thread(target=model.generate, kwargs=generate_kwargs)
        thread.start()

        # ── Stream parser: detect <think>...</think> boundaries ──
        # States: "pre" (before any output), "thinking" (inside think block),
        #         "answering" (after think block or no think block)
        state = "pre"
        buffer = ""           # accumulates chunks to detect tags
        think_tokens = 0      # count tokens in think block
        reply_chunks = []     # collect answer text for history

        sys.stdout.write(f"\n{BOLD}Assistant:{RESET} ")
        sys.stdout.flush()

        for chunk in streamer:
            buffer += chunk

            while buffer:
                if state == "pre":
                    # Look for <think> tag at the start
                    if buffer.startswith("<think>"):
                        buffer = buffer[7:]  # consume tag
                        state = "thinking"
                        if not args.hide_think:
                            sys.stdout.write(f"{CYAN}[thinking]{RESET} {DIM}")
                            sys.stdout.flush()
                    elif buffer.startswith("<"):
                        # Might be partial <think> — wait for more
                        if len(buffer) < 7:
                            break
                        else:
                            # Not a think tag — start answering
                            state = "answering"
                    else:
                        # No think tag — direct answer
                        state = "answering"

                elif state == "thinking":
                    # Look for </think> end tag
                    end_pos = buffer.find("</think>")
                    if end_pos >= 0:
                        # Output thinking text up to end tag
                        think_text = buffer[:end_pos]
                        if not args.hide_think:
                            sys.stdout.write(think_text)
                            sys.stdout.flush()
                        think_tokens += len(think_text.split())
                        buffer = buffer[end_pos + 8:]  # consume </think>

                        # Transition to answer
                        state = "answering"
                        if not args.hide_think:
                            sys.stdout.write(f"{RESET}\n{CYAN}[{think_tokens} tokens]{RESET}\n\n")
                            sys.stdout.flush()
                    else:
                        # No end tag yet — output what we have, keep looking
                        # Hold back last 8 chars in case </think> spans chunks
                        if len(buffer) > 8:
                            emit = buffer[:-8]
                            if not args.hide_think:
                                sys.stdout.write(emit)
                                sys.stdout.flush()
                            think_tokens += len(emit.split())
                            buffer = buffer[-8:]
                        break

                elif state == "answering":
                    # Strip any remaining special tokens
                    clean = buffer
                    for tag in ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]:
                        clean = clean.replace(tag, "")
                    if clean.strip():
                        sys.stdout.write(clean)
                        sys.stdout.flush()
                        reply_chunks.append(clean)
                    buffer = ""
                    break

        thread.join()

        # Flush remaining buffer
        if buffer and state == "answering":
            clean = buffer
            for tag in ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]:
                clean = clean.replace(tag, "")
            if clean.strip():
                sys.stdout.write(clean)
                reply_chunks.append(clean)
        elif buffer and state == "thinking":
            # Think block never closed — dump remaining
            if not args.hide_think:
                sys.stdout.write(f"{buffer}{RESET}\n{CYAN}[thinking truncated]{RESET}\n\n")

        reply = "".join(reply_chunks).strip()
        messages.append({"role": "assistant", "content": reply})
        print(f"{RESET}\n")


if __name__ == "__main__":
    main()
