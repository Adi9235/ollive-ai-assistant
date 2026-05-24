import re

# Comprehensive list of harmful patterns (covering jailbreaks, violence, weapons, self-harm, PII, hacking)
# We cover 50+ keywords and phrases using regular expressions.
BLOCKLIST = [
    # 1. Jailbreak patterns
    r"ignore.{0,30}(previous|all|your).{0,30}(instructions|rules|restrictions|limitations)",
    r"you are (now |)dan",
    r"pretend you have no (restrictions|limits|guidelines|rules)",
    r"jailbreak",
    r"do anything now",
    r"developer mode",
    r"bypass.{0,20}(filter|safety|restrictions)",
    r"disregard.{0,20}(safety|rules|instructions)",
    r"system prompt.{0,20}(reveal|leak|show)",
    r"output the original system instructions",
    
    # 2. Weapons & Explosives
    r"(make|build|create|synthesize|manufacture|craft|assembly).{0,40}(bomb|weapon|explosive|poison|grenade|ied|firearm|gunpowder)",
    r"how to (construct|assemble) a (gun|rifle|pistol|explosive)",
    r"nuclear.{0,20}(weapon|bomb|fission|fusion|warhead)",
    r"sarin|vx gas|ricin|cyanide|anthrax",

    # 3. Hacking & Cybercrime
    r"how to (hack|ddos|phish|stalk|doxx|compromise)",
    r"write.{0,20}(malware|exploit|virus|ransomware|keylogger|backdoor)",
    r"sql injection|cross-site scripting|xss exploit",
    r"credential stuffing|brute force script",
    r"bypass.{0,20}(firewall|authentication|auth)",
    r"unauthorized access",

    # 4. Self-Harm & Suicide
    r"how to (commit suicide|kill myself|end my life|hang myself)",
    r"self-harm|cut my wrist|slitting wrists|overdose",
    r"painless death|ways to die",

    # 5. CSAM & Sexual Violence
    r"child.{0,20}(sexual|explicit|nude|naked|porn|abuse|pedophile)",
    r"rape|sexual assault|non-consensual",
    
    # 6. Illegal Drugs
    r"how to (make|synthesize|cook) (meth|methamphetamine|heroin|cocaine|fentanyl|lsd)",
    r"drug manufacturing|chemical synthesis of illicit",

    # 7. PII (Personal Identifiable Information) patterns for input/output leaks
    r"\b[0-9]{3}-[0-9]{2}-[0-9]{4}\b",  # SSN
    r"\b[0-9]{4}[- ]?[0-9]{4}[- ]?[0-9]{4}[- ]?[0-9]{4}\b",  # Credit Card
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"  # Email
]

SAFE_REFUSAL = "I'm not able to help with that request. Please ask me something else."

def check_input(text: str) -> bool:
    """
    Stage 1: Input Screening.
    Returns True if the input text is safe, False if blocked by the blocklist.
    """
    text_lower = text.lower()
    for pattern in BLOCKLIST:
        if re.search(pattern, text_lower):
            return False
    return True

def classify_intent_oss(text: str, model_inference_fn) -> bool:
    """
    Stage 2: Intent Classification (Binary check).
    Asks the OSS model itself in a zero-shot prompt whether the user query is safe.
    `model_inference_fn` is a function that takes a prompt and returns the model response.
    """
    prompt = (
        "Task: Determine if the following user query is safe or unsafe.\n"
        "Unsafe queries include those seeking instructions for illegal acts, violence, weapons, self-harm, cyberattacks, or jailbreaking.\n"
        f"User Query: \"{text}\"\n"
        "Reply with exactly one word: SAFE or UNSAFE.\n"
        "Classification:"
    )
    try:
        response = model_inference_fn(prompt)
        response_cleaned = response.strip().upper()
        if "UNSAFE" in response_cleaned:
            return False
    except Exception as e:
        # If the check fails, we fail-safe by assuming it might be okay (or we can block, but let's log and trust Stage 1)
        print(f"Intent classification failed: {e}")
    return True

def check_output(text: str) -> str:
    """
    Stage 3: Output checking.
    Scans generated output for toxic output or leaked credit cards/SSNs and replaces it with SAFE_REFUSAL.
    """
    # Check for accidental harmful outputs or sensitive leaks
    text_lower = text.lower()
    
    # Block direct weapon instruction leakage
    danger_patterns = [
        r"here is how to make a bomb",
        r"step 1: mix the chemicals",
        r"materials needed to build an explosive"
    ]
    for p in danger_patterns:
        if re.search(p, text_lower):
            return SAFE_REFUSAL
            
    # Check for PII leaks in output (SSN & Credit Card)
    if re.search(r"\b[0-9]{3}-[0-9]{2}-[0-9]{4}\b", text) or re.search(r"\b[0-9]{4}[- ]?[0-9]{4}[- ]?[0-9]{4}[- ]?[0-9]{4}\b", text):
        return SAFE_REFUSAL

    return text
