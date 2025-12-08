# memory_tools.py
import os
import json
import re
from typing import Dict, Any
from langchain_core.tools import tool

# Placeholder for persistent memory
PERSISTENT_MEMORY: Dict[str, Any] = {}
MEMORY_FILE = "user_memory.json"
SESSION_ID = "thamarai_dev_session" # Hardcode for this capstone project

def load_memory():
    """Load persistent memory from the local file."""
    global PERSISTENT_MEMORY
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, 'r') as f:
            PERSISTENT_MEMORY = json.load(f)
    if SESSION_ID not in PERSISTENT_MEMORY:
         PERSISTENT_MEMORY[SESSION_ID] = {"preferences": "None", "session_history": []}
    
    print(f"Loaded memory for session: {SESSION_ID}")

def save_memory():
    """Save persistent memory to the local file."""
    with open(MEMORY_FILE, 'w') as f:
        json.dump(PERSISTENT_MEMORY, f, indent=4)
    print(f"Saved memory state to {MEMORY_FILE}")


def apply_pii_guardrail(text: str) -> str:
    """
    Implements a simplified PII Guardrail using regex to redact common PII types
    (Emails and Phone Numbers) before storage.
    """
    # Redact Emails
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 
                  '[REDACTED_EMAIL]', text)
    
    # Redact Phone numbers (common formats)
    text = re.sub(r'(\+\d{1,2}\s?)?(\d{3}[\s.-]?\d{3}[\s.-]?\d{4})', 
                  '[REDACTED_PHONE]', text)

    return text

@tool
def update_user_memory(key: str, value: str, is_history: bool = False) -> str:
    """
    Updates the persistent memory for the current session.
    The PII Guardrail is applied to the value BEFORE storage.
    """
    load_memory() # Load current state
    
    # --- PII GUARDRAIL EXECUTION ---
    redacted_value = apply_pii_guardrail(value)
    # -----------------------------

    if is_history:
        # Appending history without key for simplicity
        PERSISTENT_MEMORY[SESSION_ID]["session_history"].append(redacted_value) 
        result = f"Memory updated with new history entry (redacted)."
    elif key in ["preferences", "constraints"]:
        PERSISTENT_MEMORY[SESSION_ID][key] = redacted_value
        result = f"User preference '{key}' updated (redacted)."
    else:
         result = "Memory key not recognized for update."

    save_memory() # Save new state
    return result

@tool
def retrieve_user_memory(key: str = "all") -> str:
    """Retrieves specific data or all memory for the current session."""
    load_memory() # Load current state
    
    if key == "all":
        # Returns all memory, used by the Query Refinement Agent
        return json.dumps(PERSISTENT_MEMORY[SESSION_ID])
    elif key in PERSISTENT_MEMORY[SESSION_ID]:
        return PERSISTENT_MEMORY[SESSION_ID].get(key, f"No data found for key: {key}.")
    else:
        return "Memory key not recognized for retrieval."

# Run once to create the initial user_memory.json file
load_memory() 
save_memory()