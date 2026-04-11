import requests
import json
import re

OLLAMA_URL = "http://localhost:11434/api/generate"

# -----------------------------
# Call Ollama
# -----------------------------
def call_ollama(model, prompt):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]


# -----------------------------
# Split EtreCheck into sections
# -----------------------------
def split_sections(text):
    sections = {}
    current_section = "General"
    sections[current_section] = []

    for line in text.splitlines():
        # Detect section headers (basic heuristic)
        if re.match(r"^[A-Z][A-Za-z\s]+:$", line.strip()):
            current_section = line.strip()
            sections[current_section] = []
        else:
            sections[current_section].append(line)

    # Convert lists to strings
    return {k: "\n".join(v) for k, v in sections.items() if len(v) > 20}


# -----------------------------
# Analyze a section
# -----------------------------
def analyze_section(name, content):
    prompt = f"""
You are a macOS system expert.

Analyze this EtreCheck report section.

Tasks:
1. Identify issues or risks
2. Flag anything unusual or unnecessary
3. Explain impact in plain English
4. Recommend actions (priority order)

Be concise and structured.

SECTION: {name}

--- REPORT ---
{content[:12000]}
"""
    return call_ollama("mistral", prompt)


# -----------------------------
# Final summary using Llama3
# -----------------------------
def summarize(all_results):
    combined = "\n\n".join(all_results)

    prompt = f"""
You are a senior macOS performance consultant.

Given the following analysis results, produce:

1. Top 5 issues (ranked)
2. Overall system health (Good / Fair / Poor)
3. Key recommendations (simple language)
4. Anything urgent

--- ANALYSIS ---
{combined[:12000]}
"""
    return call_ollama("llama3:8b", prompt)


# -----------------------------
# Main
# -----------------------------
def main():
    with open("data/sample_report.txt", "r", encoding="utf-8") as f:
        report = f.read()

    sections = split_sections(report)

    print(f"Found {len(sections)} sections\n")

    results = []

    for name, content in sections.items():
        print(f"Analyzing: {name}")
        analysis = analyze_section(name, content)
        results.append(f"## {name}\n{analysis}")

    final_summary = summarize(results)

    # Save output
    with open("output.txt", "w", encoding="utf-8") as f:
        f.write("=== SECTION ANALYSIS ===\n\n")
        f.write("\n\n".join(results))
        f.write("\n\n=== FINAL SUMMARY ===\n\n")
        f.write(final_summary)

    print("\n✅ Analysis complete. Check output.txt")


if __name__ == "__main__":
    main()