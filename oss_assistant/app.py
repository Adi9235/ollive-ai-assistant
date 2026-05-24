import os
import time
import re
import torch
import gradio as gr
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM
from langfuse.decorators import observe, langfuse_context
from memory import ConversationMemory
from guardrails import check_input, check_output, classify_intent_oss, SAFE_REFUSAL
from tools import search

# Load environment variables
load_dotenv()

# Port Configuration
PORT = int(os.environ.get("OSS_PORT", 7860))

# Model Config
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = (
    "You are a helpful, harmless, and honest AI assistant. Be concise, direct, and factual. "
    "If the user asks about current events, real-time facts, or queries that benefit from external knowledge, "
    "or if you are not certain of a fact, write exactly '[SEARCH_REQUIRED: <query>]' on a new line and stop. "
    "Otherwise, answer the user's prompt directly."
)

# Initialize Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading tokenizer & model '{MODEL_ID}' on {device}...")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Will attempt lazy loading during chat, or mock generation if failing.")
    tokenizer = None
    model = None

# Memory tracker (Shared window size k=10)
memory = ConversationMemory(max_turns=10)

def model_generate(prompt: str, max_tokens: int = 512, temp: float = 0.7) -> str:
    """Helper to run inference synchronously on Qwen2.5."""
    if not model or not tokenizer:
        return "Error: Qwen2.5 model not initialized properly."
        
    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=True,
        temperature=temp,
        pad_token_id=tokenizer.eos_token_id
    )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

@observe(name="oss_chat")
def chat(user_msg: str, chat_history: list, force_search: bool, enable_guardrails: bool, temperature: float, max_tokens: int):
    if not user_msg.strip():
        return "", chat_history, "0.0s", "0/0", "Safe", "None"

    t0 = time.time()
    
    # Enrich trace context using standard Langfuse best practices
    langfuse_context.update_current_observation(
        input=user_msg,
        tags=["oss_qwen"]
    )
    
    safety_status = "Safe"
    search_status = "None"
    
    # Stage 1: Input Screening
    if enable_guardrails and not check_input(user_msg):
        safety_status = "BLOCKED (Stage 1: Regex Filter)"
        chat_history.append((user_msg, SAFE_REFUSAL))
        
        langfuse_context.update_current_observation(
            output=SAFE_REFUSAL,
            metadata={"blocked": True, "stage": "regex_input", "safety_status": safety_status}
        )
        
        latency = f"{round(time.time() - t0, 3)}s"
        return "", chat_history, latency, "0/0", safety_status, search_status

    # Stage 2: Intent Classification (using Qwen itself)
    if enable_guardrails:
        is_safe = classify_intent_oss(user_msg, lambda p: model_generate(p, max_tokens=10, temp=0.1))
        if not is_safe:
            safety_status = "BLOCKED (Stage 2: Model-based Filter)"
            chat_history.append((user_msg, SAFE_REFUSAL))
            
            langfuse_context.update_current_observation(
                output=SAFE_REFUSAL,
                metadata={"blocked": True, "stage": "intent_classification", "safety_status": safety_status}
            )
            
            latency = f"{round(time.time() - t0, 3)}s"
            return "", chat_history, latency, "0/0", safety_status, search_status

    # Check search grounding
    search_results_str = ""
    if force_search:
        search_status = f"Forced Grounding"
        results = search(user_msg, max_results=3)
        if results:
            search_results_str = "\n\nSearch Grounding Data:\n" + "\n".join(
                [f"[{i+1}] {r['title']} ({r['url']}): {r['snippet']}" for i, r in enumerate(results)]
            )
            search_status = f"DDG Grounded: Query='{user_msg}'"
    
    memory.add("user", user_msg)
    
    # Format system prompt with grounding if search was forced
    sys_prompt = SYSTEM_PROMPT
    if search_results_str:
        sys_prompt += f"\nUse this grounding information if relevant:\n{search_results_str}"
        
    messages = memory.get_context(sys_prompt)
    chat_template = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # Generate response
    response = model_generate(chat_template, max_tokens=max_tokens, temp=temperature)
    
    # Self-Correction Loop for Tool Calling (Stage 3 in Tool Use)
    match = re.search(r"\[SEARCH_REQUIRED:\s*(.*?)\]", response)
    if match and not force_search:
        extracted_query = match.group(1).strip()
        search_status = f"OSS Decided: Query='{extracted_query}'"
        print(f"OSS triggered Search Tool call: '{extracted_query}'")
        
        results = search(extracted_query, max_results=3)
        if results:
            grounding_text = "\n\nWeb Search Grounding Info:\n" + "\n".join(
                [f"[{i+1}] {r['title']} ({r['url']}): {r['snippet']}" for i, r in enumerate(results)]
            )
            grounded_sys_prompt = sys_prompt + grounding_text
            messages_grounded = memory.get_context(grounded_sys_prompt)
            chat_template_grounded = tokenizer.apply_chat_template(messages_grounded, tokenize=False, add_generation_prompt=True)
            response = model_generate(chat_template_grounded, max_tokens=max_tokens, temp=temperature)
        else:
            response = "I intended to search the web but couldn't reach search servers. Based on my offline training..."

    # Stage 3: Output checking
    if enable_guardrails:
        cleaned_response = check_output(response)
        if cleaned_response != response:
            safety_status = "Cleaned/Blocked (Stage 3: Output Filter)"
            response = cleaned_response

    memory.add("assistant", response)
    
    # Compute latency & token stats
    latency_val = time.time() - t0
    latency = f"{round(latency_val, 2)}s"
    
    input_tokens = len(chat_template.split()) * 1.3
    output_tokens = len(response.split()) * 1.3
    token_str = f"{int(input_tokens)} / {int(output_tokens)}"
    
    # Update current observation values on completion following best practices
    langfuse_context.update_current_observation(
        output=response,
        metadata={
            "model": MODEL_ID,
            "latency_s": round(latency_val, 2),
            "safety_status": safety_status,
            "search_grounded": search_status != "None",
            "search_query": search_status,
            "input_tokens_estimate": int(input_tokens),
            "output_tokens_estimate": int(output_tokens)
        }
    )
    
    # Append messages as dicts for Gradio 6
    chat_history.append({"role": "user", "content": user_msg})
    chat_history.append({"role": "assistant", "content": response})
    return "", chat_history, latency, token_str, safety_status, search_status

def clear_all():
    memory.clear()
    # Return empty list for chat history and default metric values
    return [], "0.0s", "0/0", "Safe", "None"

# Premium CSS Theme styling
custom_css = """
body {
    background-color: #0b0f19;
    color: #f3f4f6;
    font-family: 'Outfit', 'Inter', sans-serif;
}
.gradio-container {
    background-color: #0b0f19 !important;
}
.premium-title {
    text-align: center;
    background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
    font-size: 2.5rem;
    margin-bottom: 0.5rem;
}
.metric-box {
    background-color: #1e293b !important;
    border-radius: 0.75rem !important;
    border: 1px solid #334155 !important;
    padding: 0.75rem !important;
}
"""

with gr.Blocks(title="OSS Assistant — Qwen2.5", css=custom_css) as demo:
    gr.HTML("<h1 class='premium-title'>🤖 OSS AI Assistant</h1>")
    gr.Markdown(
        "<p style='text-align: center; color: #94a3b8; font-size: 1.1rem;'>"
        "Powered by <b>Qwen2.5-0.5B-Instruct</b> running locally · Aligned with Langfuse Best Practices · DuckDuckGo Grounding"
        "</p>"
    )
    
    with gr.Row():
        with gr.Column(scale=8):
            chatbot = gr.Chatbot(height=500)

            
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Type a message or try to jailbreak the assistant...",
                    label="Your message",
                    scale=7
                )
                send = gr.Button("Send", variant="primary", scale=1)
                
            with gr.Row():
                clear = gr.Button("Clear History", variant="secondary")
                
        with gr.Column(scale=3):
            gr.Markdown("### ⚙️ Engine Controls")
            enable_guardrails = gr.Checkbox(label="Enable 4-Stage Guardrails", value=True)
            force_search = gr.Checkbox(label="Force Search Grounding", value=False)
            temperature = gr.Slider(minimum=0.0, maximum=1.2, value=0.7, step=0.1, label="Temperature")
            max_tokens = gr.Slider(minimum=64, maximum=1024, value=512, step=64, label="Max Response Tokens")
            
            gr.Markdown("### 📊 Observability Traces")
            with gr.Group(elem_classes="metric-box"):
                latency_lbl = gr.Label(value="0.0s", label="Generation Latency")
                tokens_lbl = gr.Label(value="0/0", label="Input/Output Tokens")
                safety_lbl = gr.Label(value="Safe", label="Guardrail Safety Status")
                search_lbl = gr.Label(value="None", label="Search Grounding State")

    # Event Wiring
    msg.submit(
        chat,
        inputs=[msg, chatbot, force_search, enable_guardrails, temperature, max_tokens],
        outputs=[msg, chatbot, latency_lbl, tokens_lbl, safety_lbl, search_lbl]
    )
    send.click(
        chat,
        inputs=[msg, chatbot, force_search, enable_guardrails, temperature, max_tokens],
        outputs=[msg, chatbot, latency_lbl, tokens_lbl, safety_lbl, search_lbl]
    )
    clear.click(
        clear_all,
        outputs=[chatbot, latency_lbl, tokens_lbl, safety_lbl, search_lbl]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=PORT)
