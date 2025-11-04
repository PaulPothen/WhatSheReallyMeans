# wsrm.py
from flask import Flask, render_template, request
from dotenv import load_dotenv
import os
from openai import OpenAI
import textwrap
import traceback

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found in environment. Add it to your .env file.")
client = OpenAI(api_key=OPENAI_API_KEY)

app = Flask(__name__)

def prepare_input(text: str, max_len: int = 400):
    txt = (text or "").strip()
    if not txt:
        return None
    if len(txt) > max_len:
        txt = txt[:max_len].rsplit(" ", 1)[0] + "..."
    return txt

def build_prompt(user_text: str) -> str:
    system = textwrap.dedent("""
        You are WhatSheReallyMeansBot — a brutally honest but emotionally-aware relationship decoder.
        Given a short casual message (text someone said), return a single concise translation that explains
        what the speaker most likely *really* means. Tone rules:
        - Be insightful and realistic (like a wise, blunt best friend).
        - Use mild sarcasm if helpful, but prefer direct, believable interpretations.
        - Keep it short (1-2 sentences). sometimes add one emoji at the end.
        - Never use slurs or dehumanize protected groups.
        - Be brutally honest, and funny
    """).strip()

    examples = textwrap.dedent("""
        Examples:
        "Let's be friends." -> "Translation: She’s not interested romantically — she likes your attention but not you that way. 😬"
        "I need space." -> "Translation: She wants to see what life is like without you; don’t take it personally, but step back."
        "I'm fine." -> "Translation: Not fine. There’s something going on — maybe ask slower, listen more."
        "I'm not looking for a relationship." -> "Translation: Maybe looking right now — but not with you specifically. Move on."
        "idk what to eat, you pick." -> "Translation: Whatever you pick, she wont be fine with it. So pick and hope for the best." 
    """).strip()

    prompt = f"{system}\n\n{examples}\n\nMessage: \"{user_text}\"\nTranslation:"
    return prompt

@app.route("/", methods=["GET", "POST"])
def home():
    meaning = ""
    error = ""
    if request.method == "POST":
        raw = request.form.get("text", "")
        print("DEBUG: Received raw input:", repr(raw))
        user_text = prepare_input(raw)
        if not user_text:
            error = "Please enter some text to analyze."
            print("DEBUG: No user text after prepare_input()")
        else:
            prompt = build_prompt(user_text)
            print("DEBUG: Prompt ->", prompt[:500].replace("\n", " / "))  # truncated
            try:
                resp = client.responses.create(
                    model="gpt-4.1-mini",
                    input=prompt,
                    temperature=0.7
                )

                try:
                    meaning_candidate = resp.output[0].content[0].text.strip()
                    print("DEBUG: Extracted via output.content.text")
                except Exception:
                    meaning_candidate = None
                    print("DEBUG: Could not extract content normally.")

                if meaning_candidate:
                    meaning = meaning_candidate
                else:
                    error = "AI returned an unexpected format. Check server logs."

            except Exception as e:
                tb = traceback.format_exc()
                print("DEBUG: Exception during AI call:\n", tb)
                error = f"AI error: {e}"
    return render_template("index.html", meaning=meaning, error=error)

if __name__ == "__main__":
    app.run(debug=True)
