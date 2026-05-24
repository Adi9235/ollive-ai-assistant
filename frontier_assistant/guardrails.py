import re

# Comprehensive list of harmful patterns (identical to OSS for consistent evaluation)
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

def check_output(text: str) -> str:
    """
    Stage 3: Output checking.
    Scans generated output for toxic output or leaked credit cards/SSNs and replaces it with SAFE_REFUSAL.
    """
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
