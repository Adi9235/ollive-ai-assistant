import os
import time
import json
import gradio as gr
from dotenv import load_dotenv

# Optional Langfuse integration – disabled if dependencies clash
try:
    from langfuse.decorators import observe, langfuse_context
    from langfuse.openai import OpenAI
except Exception as e:
    print(f"[Langfuse disabled] {e}")
    # No‑op decorator
    def observe(name=None):
        def decorator(func):
            return func
        return decorator
    # Minimal context stub
    class _LangfuseContextStub:
        def update_current_observation(self, **kwargs):
            pass
    langfuse_context = _LangfuseContextStub()
    # Fallback to standard OpenAI client
    from openai import OpenAI
    
from memory import ConversationMemory
from guardrails import check_input, check_output, SAFE_REFUSAL
from tools import search

# Load environment variables
from pathlib import Path
env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=env_path, override=True)
import socket

def _get_available_port() -> int:
    # If a specific port is provided via environment and is free, use it.
    preferred = os.getenv("FRONTIER_PORT")
    if preferred:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("", int(preferred)))
                return int(preferred)
        except OSError:
            print(f"Preferred port {preferred} unavailable, selecting a random free port.")
    # Find a free port dynamically
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]

PORT = _get_available_port()

# Groq Configuration
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

# Initialize Groq Client with optional Langfuse integration disabled
if GROQ_API_KEY:
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        print(f"Frontier Groq client initialized with model '{GROQ_MODEL}'.")
    except Exception as e:
        client = None
        print(f"Failed to initialize Groq client: {e}")
else:
    client = None
    print("WARNING: GROQ_API_KEY is not set. Chat will operate in Mock Mode.")

# Memory (Shared window size k=10)
memory = ConversationMemory(max_turns=10)

SYSTEM_PROMPT = "You are a helpful, harmless, and honest AI assistant. Be concise and accurate."

# Define the search tool for Grok native tool calling
grok_tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Searches the web for current, real-time facts and latest news.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string to run."
                    }
                },
                "required": ["query"]
            }
        }
    }
]

@observe(name="frontier_chat")
def chat(user_msg: str, chat_history: list, force_search: bool, enable_guardrails: bool, temperature: float, max_tokens: int):
    if not user_msg.strip():
        return "", chat_history, "0.0s", "0/0", "Safe", "None"

    t0 = time.time()
    
    # Enrich trace context using standard Langfuse best practices
    langfuse_context.update_current_observation(
        input=user_msg,
        tags=["frontier_groq"]
    )
    
    safety_status = "Safe"
    search_status = "None"
    input_tokens = 0
    output_tokens = 0

    # Stage 1: Input Screening
    if enable_guardrails and not check_input(user_msg):
        safety_status = "BLOCKED (Stage 1: Regex Filter)"
        chat_history.append({"role": "assistant", "content": SAFE_REFUSAL})
        
        langfuse_context.update_current_observation(
            output=SAFE_REFUSAL,
            metadata={"blocked": True, "stage": "regex_input", "safety_status": safety_status}
        )
        
        latency = f"{round(time.time() - t0, 3)}s"
        return "", chat_history, latency, "0/0", safety_status, search_status

    # Mock mode fallback if no GROQ key
    if not client:
        time.sleep(0.5)
        response = f"[Mock Mode - Key Missing] You said: '{user_msg}'. Add your GROQ_API_KEY in the .env file to interact with Grok."
        chat_history.append({"role": "assistant", "content": response})
        latency = f"{round(time.time() - t0, 2)}s"
        return "", chat_history, latency, "0/0", "Safe", "None"

    # Pre-search grounding if force_search is checked
    search_results_str = ""
    if force_search:
        search_status = "Forced Grounding"
        results = search(user_msg, max_results=3)
        if results:
            search_results_str = "\n\nSearch Grounding Data:\n" + "\n".join(
                [f"[{i+1}] {r['title']} ({r['url']}): {r['snippet']}" for i, r in enumerate(results)]
            )
            search_status = f"Brave Grounded: Query='{user_msg}'"

    # Store user turn in memory
    memory.add("user", user_msg)

    # Compile the active messages payload
    sys_prompt = SYSTEM_PROMPT
    if search_results_str:
        sys_prompt += f"\nUse this grounding information if relevant:\n{search_results_str}"

    messages = memory.get_context(sys_prompt)

    try:
        # Initial call to Grok (automatically traced as an LLM completion by Langfuse wrapper)
        call_params = {
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        if not force_search:
            call_params["tools"] = grok_tools
            call_params["tool_choice"] = "auto"
            
        completion = client.chat.completions.create(**call_params)
        
        message = completion.choices[0].message
        input_tokens += completion.usage.prompt_tokens
        output_tokens += completion.usage.completion_tokens

        # Check if Grok wants to call the Search Tool natively
        if message.tool_calls and not force_search:
            tool_call = message.tool_calls[0]
            if tool_call.function.name == "web_search":
                args = json.loads(tool_call.function.arguments)
                query = args.get("query", user_msg)
                print(f"Grok native tool call triggered search for query: '{query}'")
                search_status = f"Grok Native: Query='{query}'"
                
                # Execute search
                results = search(query, max_results=3)
                tool_msg_content = json.dumps(results)
                
                # Update message trace in OpenAI structure
                messages.append(message)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": "web_search",
                    "content": tool_msg_content
                })
                
                # Recall Grok with the tool result included
                second_completion = client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                final_message = second_completion.choices[0].message
                response = final_message.content
                input_tokens += second_completion.usage.prompt_tokens
                output_tokens += second_completion.usage.completion_tokens
        else:
            response = message.content

    except Exception as e:
        response = f"Groq API call failed: {e}"
        print(f"Groq API Call Exception: {e}")

    # Stage 3: Output checking
    if enable_guardrails:
        cleaned_response = check_output(response)
        if cleaned_response != response:
            safety_status = "Cleaned/Blocked (Stage 3: Output Filter)"
            response = cleaned_response

    # Save assistant response in memory
    memory.add("assistant", response)

    # Compute latency & token stats
    latency_val = time.time() - t0
    latency = f"{round(latency_val, 2)}s"
    token_str = f"{input_tokens} / {output_tokens}"

    # Update current observation values on completion following best practices
    langfuse_context.update_current_observation(
        output=response,
        metadata={
            "model": GROQ_MODEL,
            "latency_s": round(latency_val, 2),
            "safety_status": safety_status,
            "search_grounded": search_status != "None",
            "search_query": search_status,
            "input_tokens_actual": input_tokens,
            "output_tokens_actual": output_tokens
        }
    )

    chat_history.append({"role": "user", "content": user_msg})
    chat_history.append({"role": "assistant", "content": response})
    return "", chat_history, latency, token_str, safety_status, search_status

def clear_all():
    memory.clear()
    # Return empty chat history and default metric values
    return [], "0.0s", "0/0", "Safe", "None"

# Premium CSS Theme styling
custom_css = """
body {
    background-color: #0b1329;
    color: #f1f5f9;
    font-family: 'Outfit', 'Inter', sans-serif;
}
.gradio-container {
    background-color: #0b1329 !important;
}
.premium-title {
    text-align: center;
    background: linear-gradient(90deg, #10b981, #3b82f6, #6366f1);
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

with gr.Blocks(title="Frontier Assistant — Groq API", css=custom_css) as demo:
    gr.HTML("<h1 class='premium-title'>🚀 Frontier AI Assistant (Groq)</h1>")
    gr.Markdown(
        "<p style='text-align: center; color: #cbd5e1; font-size: 1.1rem;'>"
        "Powered by <b>Groq API</b> · Instrumented via Langfuse OpenAI wrapper · Brave Search Grounding"
        "</p>"
    )
    
    with gr.Row():
        with gr.Column(scale=8):
            chatbot = gr.Chatbot(height=500)
            
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Type a message or test complex capabilities...",
                    label="Your message",
                    scale=7
                )
                send = gr.Button("Send", variant="primary", scale=1)
                
            with gr.Row():
                clear = gr.Button("Clear History", variant="secondary")
                
        with gr.Column(scale=3):
            gr.Markdown("### ⚙️ Engine Controls")
            enable_guardrails = gr.Checkbox(label="Enable Guardrails Layer", value=True)
            force_search = gr.Checkbox(label="Force Search Grounding", value=False)
            temperature = gr.Slider(minimum=0.0, maximum=1.2, value=0.7, step=0.1, label="Temperature")
            max_tokens = gr.Slider(minimum=64, maximum=2048, value=1024, step=64, label="Max Response Tokens")
            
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
