import os
import csv
import json
import random
from groq import Groq
import httpx

# =========================
# CONFIG
# =========================
MODEL = "llama-3.1-8b-instant"
OUTPUT_FILE = "grok_email_dataset.csv"

# update count accordingly
TOTAL_PHISHING = 5000
TOTAL_LEGIT = 5000

client = Groq(
    api_key="API_KEY", # update api key from groq website
    timeout=httpx.Timeout(60.0, connect=60.0)
)

# =========================
# VARIATIONS
# =========================
VARIATIONS = {
    "tone": ["urgent", "formal", "casual", "friendly", "neutral"],
    "structure": ["structured", "semi-structured", "free text"],
    "length": ["short", "medium", "long"],
    "grammar": ["perfect", "slightly imperfect"],
}

def random_variation():
    return {
        "tone": random.choice(VARIATIONS["tone"]),
        "structure": random.choice(VARIATIONS["structure"]),
        "length": random.choice(VARIATIONS["length"]),
        "grammar": random.choice(VARIATIONS["grammar"]),
    }

# =========================
# TEMPLATES
# =========================
PHISHING_TEMPLATES = [
    {
        "id": "bank_urgent",
        "intent": "credential_harvesting",
        "impersonation": "bank",
        "prompt": "Impersonate a bank. Claim suspicious activity and ask the user to verify their account via a link."
    },
    {
        "id": "it_support",
        "intent": "malware_delivery",
        "impersonation": "it_support",
        "prompt": "Impersonate IT support asking the user to install a mandatory update via link."
    },
    {
        "id": "ceo_bec",
        "intent": "financial_scam",
        "impersonation": "ceo",
        "prompt": "Impersonate a CEO requesting an urgent wire transfer."
    },
    {
        "id": "delivery_scam",
        "intent": "credential_harvesting",
        "impersonation": "delivery",
        "prompt": "Impersonate a courier company about failed delivery requiring action."
    },
    {
        "id": "subscription",
        "intent": "payment_scam",
        "impersonation": "subscription",
        "prompt": "Notify about subscription renewal and ask user to cancel via link."
    },
]

LEGIT_TEMPLATES = [
    {
        "id": "meeting",
        "intent": "meeting",
        "impersonation": "none",
        "prompt": "Write a normal workplace meeting invitation email."
    },
    {
        "id": "hr_policy",
        "intent": "hr",
        "impersonation": "none",
        "prompt": "Write an HR policy update email."
    },
    {
        "id": "software_update",
        "intent": "update",
        "impersonation": "none",
        "prompt": "Write an IT maintenance notification email."
    },
    {
        "id": "security_alert",
        "intent": "security",
        "impersonation": "bank",
        "prompt": "Write a real bank security alert email WITHOUT asking for credentials."
    },
    {
        "id": "password_reset",
        "intent": "security",
        "impersonation": "cloud",
        "prompt": "Write a legitimate password reset email."
    },
]

# =========================
# PROMPT BUILDER
# =========================
def build_prompt(base_prompt, variation):
    return f"""
You are generating synthetic data for phishing detection research.

TASK:
Write a realistic EMAIL with a subject and body.

STRICT RULES:
- Do NOT use placeholders
- Use realistic names
- Use real organizations
- No template text like Dear User
- No explanation
- Return ONLY strict JSON
- No markdown
- No code blocks

OUTPUT FORMAT:
{{"subject":"...","body":"..."}}

EMAIL INSTRUCTIONS:
{base_prompt}

STYLE:
- Tone: {variation['tone']}
- Structure: {variation['structure']}
- Length: {variation['length']}
- Grammar: {variation['grammar']}
"""

# =========================
# GENERATE ONE EMAIL
# =========================
import time
from groq import APITimeoutError, InternalServerError, RateLimitError

def generate_email(template, label, idx, max_retries=3):
    variation = random_variation()
    prompt = build_prompt(template["prompt"], variation)

    # Retry loop
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.9
            )

            text = response.choices[0].message.content.strip()

            # remove markdown fences
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:-1]).strip()

            subject = ""
            body = ""

            try:
                result = json.loads(text)
                subject = result.get("subject", "").strip()
                body = result.get("body", "").strip()
            except:
                try:
                    if '"subject"' in text and '"body"' in text:
                        subject_start = text.find('"subject"')
                        body_start = text.find('"body"')
                        subject_part = text[subject_start:body_start]
                        body_part = text[body_start:]
                        subject = subject_part.split(":", 1)[1].strip().strip('",{}')
                        body = body_part.split(":", 1)[1].strip().strip('",{}')
                    else:
                        lines = text.split("\n", 1)
                        subject = lines[0].strip()
                        body = lines[1].strip() if len(lines) > 1 else text
                except:
                    subject = ""
                    body = text

            return {
                "id": idx,
                "label": label,
                "label_name": "phishing" if label == 1 else "legit",
                "template_id": template["id"],
                "intent": template["intent"],
                "impersonation": template["impersonation"],
                "subject": subject,
                "body": body,
                "tone": variation["tone"],
                "structure": variation["structure"],
                "length": variation["length"],
                "grammar": variation["grammar"]
            }

        except (APITimeoutError, RateLimitError, InternalServerError) as e:
            print(f"  [!] API Error on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                print("  [*] Retrying in 5 seconds...")
                time.sleep(5)
            else:
                print("  [!] Max retries reached. Skipping this email.")
                return None # Return None if all retries fail
        except Exception as e:
            print(f"  [!] Unexpected error: {e}")
            return None

# =========================
# MAIN
# =========================
def main():
    seen_emails = set()

    target_total = TOTAL_PHISHING + TOTAL_LEGIT

    jobs = (
        [
            (PHISHING_TEMPLATES[i % len(PHISHING_TEMPLATES)], 1)
            for i in range(TOTAL_PHISHING)
        ]
        +
        [
            (LEGIT_TEMPLATES[i % len(LEGIT_TEMPLATES)], 0)
            for i in range(TOTAL_LEGIT)
        ]
    )

    random.shuffle(jobs)

    idx = 1
    attempts = 0
    max_attempts = target_total * 3

    # Define the exact column names your generate_email function produces
    fieldnames = [
        "id", "label", "label_name", "template_id", "intent", 
        "impersonation", "subject", "body", "tone", "structure", 
        "length", "grammar"
    ]

    print(f"Starting generation. Target: {target_total} emails.")
    print(f"Saving incrementally to {OUTPUT_FILE}...")

    # Open the file in write mode and keep it open during the loop
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        # Write the column headers first
        writer.writeheader()

        while idx <= target_total and attempts < max_attempts:
            template, label = random.choice(jobs)

            print(f"Generating {idx}/{target_total} -> {template['id']}")

            record = generate_email(template, label, idx)
            
            # ADD THIS CHECK:
            if record is None:
                attempts += 1
                continue # Skip the rest of the loop and try a new email

            signature = (
                record["subject"].strip().lower() +
                " " +
                record["body"].strip().lower()
            )

            if signature not in seen_emails:
                seen_emails.add(signature)
                
                # Write the individual record to the CSV
                writer.writerow(record)
                
                # IMPORTANT: Force the operating system to write to disk immediately
                f.flush() 
                
                idx += 1
            else:
                print("Duplicate skipped")

            attempts += 1

    print(f"\nDONE -> {OUTPUT_FILE}")
    print(f"Generated unique emails: {idx - 1}")

if __name__ == "__main__":
    main()
