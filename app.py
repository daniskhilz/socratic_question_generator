import json
import time
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pypdf import PdfReader
from google import genai
from google.genai import types
from openai import OpenAI
import anthropic

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Socratic Critical-Thinking Assessment Engine",
    page_icon=":material/school:",
    layout="wide"
)

st.title(":material/school: Socratic Question & Critical-Thinking Assessment System")
st.caption("Powered by Gemini, Groq & Claude | Aligned with Bloom's Revised Taxonomy & Socratic Inquiry")

# SIDEBAR: API KEY & CONFIGURATION

with st.sidebar:
    st.header(":material/settings: System Configuration")
    provider = st.selectbox(
        "Select LLM Provider",
        ["Google Gemini (Free Tier)", "Groq Cloud (Free Tier)", "Anthropic Claude (Paid API)"]
    )
    api_key = st.text_input("Enter API Key", type="password", help="Paste your Gemini, Groq, or Anthropic API key")

    if provider == "Google Gemini (Free Tier)":
        model_choice = st.selectbox("Select Model", ["gemini-3.5-flash-lite", "gemini-3.6-flash"])
    elif provider == "Groq Cloud (Free Tier)":
        model_choice = st.selectbox("Select Model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
    else:
        model_choice = st.selectbox("Select Model", ["claude-haiku-5-5", "claude-sonnet-5-5"])
    st.divider()
    st.markdown("### :material/analytics: Critical-Thinking Scale")
    st.markdown("""
    - **1 – Remember:** Recall facts/definitions
    - **2 – Understand:** Explain concepts
    - **3 – Apply:** Use knowledge in new scenarios
    - **4 – Analyze:** Compare, contrast & examine causes
    - **5 – Evaluate:** Critique, judge & justify decisions
    - **6 – Create:** Design solutions & formulate hypotheses
    """)

# PDF TEXT EXTRACTOR

def extract_text_from_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    text = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)
    return "\n".join(text)

def parse_json_loose(raw: str):
    """Parse JSON even if the model adds extra text, fences, or wrapper objects."""
    raw = raw.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("["), raw.rfind("]")
        if start == -1 or end <= start:
            raise ValueError(f"Model did not return a JSON array. Raw output:\n{raw[:500]}")
        data = json.loads(raw[start:end + 1])
    # Unwrap {"questions": [...]} style wrappers
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if len(lists) == 1:
            data = lists[0]
    return data

# KEY-SAFETY HELPERS

def safe_err(e: Exception, key: str) -> str:
    """Return an error message with any copy of the API key scrubbed out."""
    msg = str(e)
    if key:
        msg = msg.replace(key, "***")
        if len(key) > 8:  # also scrub the partial fragments some providers echo back
            msg = msg.replace(key[:8], "***").replace(key[-4:], "***")
    return msg

def is_auth_error(e: Exception) -> bool:
    """Detect bad/expired-key errors so we don't pointlessly retry them."""
    status = getattr(e, "status_code", None) or getattr(e, "code", None)
    if status in (401, 403):
        return True
    text = str(e).lower()
    return any(t in text for t in (
        "api key not valid", "invalid api key", "incorrect api key",
        "invalid x-api-key", "unauthorized", "authentication", "permission denied"
    ))

# LLM CALLER WITH AUTO-RETRY

def call_llm_json(provider_name: str, key: str, model_name: str, prompt: str, temperature: float = 0.4):
    last_error = None
    for attempt in range(3):
        try:
            if provider_name == "Google Gemini (Free Tier)":
                client = genai.Client(api_key=key)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=temperature
                    )
                )
                return parse_json_loose(response.text)
            
            elif provider_name == "Groq Cloud (Free Tier)":
                client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You must respond ONLY with valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature
                )
                raw = response.choices[0].message.content or ""
                return parse_json_loose(raw)

            else:  # Anthropic Claude (Official Native SDK)
                client = anthropic.Anthropic(api_key=key)
                response = client.messages.create(
                    model=model_name,
                    max_tokens=4096,
                    system="Respond strictly with valid raw JSON only. No markdown fences or extra text.",
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )
                raw = "\n".join(b.text for b in response.content if b.type == "text")
                return parse_json_loose(raw)


        except Exception as e:
            last_error = e
            if is_auth_error(e):
                break  # a wrong key will never succeed on retry
            time.sleep(3)

    raise RuntimeError(safe_err(last_error, key)) from None

# HELPER FUNCTIONS

def generate_socratic_questions(provider_name: str, key: str, model_name: str, study_text: str, num_q: int, bloom_levels: list) -> list:
    levels_str = ", ".join(bloom_levels)
    prompt = f"""
    You are an expert Socratic tutor and educational assessment designer.
    Analyze the lecture passage below and generate {num_q} critical-thinking questions strictly targeting these Bloom's Revised Taxonomy levels: [{levels_str}].

    Rules:
    1. Do NOT ask simple factual recall ("What is...", "Define...") questions.
    2. Use Socratic inquiry principles: challenge assumptions, ask for justification, explore implications, or compare perspectives.
    3. For each question, provide TWO progressive Socratic hints (Hint 1 nudges thinking; Hint 2 narrows the angle without giving away the answer).
    4. Provide concise Expected Reasoning Points for educator self-assessment.
    5. Assign the exact Bloom Level, a Bloom Critical-Thinking Score (3 to 6), and a Socratic Quality Score (1 to 5).

    Return ONLY a valid JSON array of objects with these exact keys:
    [
      {{
        "question": "string",
        "bloom_level": "Apply | Analyze | Evaluate | Create",
        "bloom_score": integer (3 to 6),
        "socratic_score": integer (1 to 5),
        "socratic_dimension": "Clarifying Concepts | Probing Assumptions | Examining Evidence | Exploring Implications",
        "hint_1": "string",
        "hint_2": "string",
        "expected_reasoning": "string"
      }}
    ]

    Lecture Passage:
    \"\"\"{study_text[:6000]}\"\"\"
    """
    return call_llm_json(provider_name, key, model_name, prompt, temperature=0.4)


def generate_baseline_questions(provider_name: str, key: str, model_name: str, study_text: str, num_q: int) -> list:
    prompt = f"""
    Generate {num_q} study quiz questions from the text below.
    Return ONLY a valid JSON array of strings, like ["Question 1?", "Question 2?"].

    Text:
    \"\"\"{study_text[:6000]}\"\"\"
    """
    return call_llm_json(provider_name, key, model_name, prompt, temperature=0.7)


def evaluate_questions_batch(provider_name: str, key: str, model_name: str, study_text: str, questions: list, system_label: str) -> list:
    q_list_formatted = "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions)])
    prompt = f"""
    You are an impartial educational rubric evaluator. Score each question below based on the source text using two scales:
    1. bloom_score (1 to 6): 1=Remember, 2=Understand, 3=Apply, 4=Analyze, 5=Evaluate, 6=Create. (Higher-Order Critical Thinking = 4, 5, or 6).
    2. socratic_score (1 to 5): 1=Closed/factual lookup, 3=Moderately open-ended, 5=Deep Socratic inquiry probing assumptions, evidence, or implications without spoilers.

    Return ONLY a valid JSON array of objects:
    [
      {{
        "system": "{system_label}",
        "question": "exact question text",
        "bloom_tier": "Remember | Understand | Apply | Analyze | Evaluate | Create",
        "bloom_score": integer (1 to 6),
        "socratic_score": integer (1 to 5)
      }}
    ]

    Source Text:
    \"\"\"{study_text[:4000]}\"\"\"

    Questions to Evaluate:
    {q_list_formatted}
    """
    return call_llm_json(provider_name, key, model_name, prompt, temperature=0.1)

# MAIN TABS

tab1, tab2 = st.tabs([":material/psychology: Socratic Question Generator", ":material/bar_chart: Baseline vs. Socratic Benchmark "])

# TAB 1: QUESTION GENERATOR & HINT SCAFFOLDING

with tab1:
    st.subheader("1. Upload or Paste Lecture Material")
    input_method = st.radio("Input Source:", ["Paste Lecture Text", "Upload PDF Handout"], horizontal=True)

    study_text = ""
    if input_method == "Paste Lecture Text":
        study_text = st.text_area(
            "Paste your lecture notes or textbook passage here:",
            height=180,
            placeholder="Example: Photosynthesis is the biochemical process by which green plants convert light energy into chemical energy..."
        )
    else:
        uploaded_pdf = st.file_uploader("Upload a digital PDF handout", type=["pdf"])
        if uploaded_pdf is not None:
            study_text = extract_text_from_pdf(uploaded_pdf)
            st.success(f"Extracted {len(study_text)} characters from PDF.")
            with st.expander("Preview Extracted Text"):
                st.write(study_text[:1500] + ("..." if len(study_text) > 1500 else ""))

    col1, col2 = st.columns([1, 2])
    with col1:
        num_questions = st.slider("Number of Questions", min_value=2, max_value=8, value=4)
    with col2:
        selected_blooms = st.multiselect(
            "Target Higher-Order Bloom Tiers",
            ["Apply", "Analyze", "Evaluate", "Create"],
            default=["Analyze", "Evaluate", "Create"]
        )

    if st.button("Generate Socratic Assessment", type="primary"):
        if not api_key:
            st.error("Please enter your API key in the left sidebar first.")
        elif not study_text.strip():
            st.warning("Please paste some lecture notes or upload a PDF first.")
        elif not selected_blooms:
            st.warning("Please select at least one Bloom's Taxonomy tier.")
        else:
            with st.spinner("Applying Socratic & Bloom's pedagogical rules..."):
                try:
                    results = generate_socratic_questions(provider, api_key, model_choice, study_text, num_questions, selected_blooms)
                    st.session_state["generated_results"] = results
                except Exception as e:
                    st.error(f"Error generating questions: {safe_err(e, api_key)}")

    if "generated_results" in st.session_state:
        st.divider()
        st.subheader("2. Generated Critical-Thinking Questions & Socratic Scaffolding")
        results = st.session_state["generated_results"]

        # Summary metrics row
        avg_bloom = sum(item["bloom_score"] for item in results) / len(results)
        avg_socratic = sum(item["socratic_score"] for item in results) / len(results)
        m1, m2, m3 = st.columns(3)
        m1.metric("Questions Generated", len(results))
        m2.metric("Avg. Bloom Critical-Thinking Score", f"{avg_bloom:.1f} / 6.0")
        m3.metric("Avg. Socratic Adherence Score", f"{avg_socratic:.1f} / 5.0")

        for idx, item in enumerate(results, start=1):
            with st.container(border=True):
                st.markdown(f"#### Q{idx}. {item['question']}")
                st.markdown(
                    f"**Bloom Level:** `{item['bloom_level']}` (Scale: **{item['bloom_score']}/6**) &nbsp;|&nbsp; "
                    f"**Socratic Dimension:** `{item['socratic_dimension']}` (Score: **{item['socratic_score']}/5**)"
                )
                c1, c2, c3 = st.columns(3)
                with c1:
                    with st.expander("Progressive Hint 1", icon=":material/lightbulb:"):
                        st.info(item["hint_1"])
                with c2:
                    with st.expander("Progressive Hint 2", icon=":material/search:"):
                        st.info(item["hint_2"])
                with c3:
                    with st.expander("Expected Reasoning Guide", icon=":material/check_circle:"):
                        st.success(item["expected_reasoning"])

                # Export CSV
        df_export = pd.DataFrame(results)
        st.download_button(
            label="Download Socratic Question Set (CSV)",
            data=df_export.to_csv(index=False).encode("utf-8"),
            file_name="socratic_questions_output.csv",
            mime="text/csv"
        )

# TAB 2: BASELINE VS. SOCRATIC BENCHMARK (FOR CHAPTER 4)

with tab2:
    st.subheader("Automated Model/Prompt Evaluation (Baseline vs. Socratic Engine)")
    st.markdown(
        "Run the same study passage through a **Standard Generic Prompt (Baseline)** and **Your Socratic Engine** "
        "to generate quantitative comparison tables and charts for **Analysis**."
    )

    bench_text = st.text_area(
        "Benchmark Passage:",
        value="",
        height=140,
        placeholder="Paste any study passage or dataset text here to compare..."
    )
    bench_num = st.slider("Questions per System to Compare", min_value=3, max_value=6, value=4)

    if st.button("Run Comparative Evaluation", type="primary"):
        if not api_key:
            st.error("Please enter your API key in the left sidebar first.")
        elif not bench_text.strip():
            st.warning("Please provide a benchmark text passage.")
        else:
            with st.spinner("Running Baseline vs. Socratic Engine and scoring outputs..."):
                try:
                    base_qs = generate_baseline_questions(provider, api_key, model_choice, bench_text, bench_num)
                    time.sleep(2)

                    soc_objs = generate_socratic_questions(provider, api_key, model_choice, bench_text, bench_num, ["Analyze", "Evaluate", "Create"])
                    soc_qs = [obj["question"] for obj in soc_objs]
                    time.sleep(2)

                    eval_base = evaluate_questions_batch(provider, api_key, model_choice, bench_text, base_qs, "Standard Baseline Prompt")
                    for r in eval_base: r["system"] = "Standard Baseline Prompt"
                    time.sleep(2)
                    eval_soc = evaluate_questions_batch(provider, api_key, model_choice, bench_text, soc_qs, "Proposed Socratic Engine")
                    for r in eval_soc: r["system"] = "Proposed Socratic Engine"

                    df_bench = pd.DataFrame(eval_base + eval_soc)
                    st.session_state["bench_df"] = df_bench
                except Exception as e:
                    st.error(f"Benchmark error: {safe_err(e, api_key)}")


    if "bench_df" in st.session_state:
        df_bench = st.session_state["bench_df"]
        st.divider()
        st.subheader("Benchmark Evaluation Results")

        # Calculate Summary Metrics
        summary_rows = []
        for sys_name, group in df_bench.groupby("system"):
            hots_rate = (group["bloom_score"] >= 4).mean() * 100
            avg_b = group["bloom_score"].mean()
            avg_s = group["socratic_score"].mean()
            summary_rows.append({
                "System": sys_name,
                "Higher-Order Thinking Rate (Bloom >= 4)": f"{hots_rate:.1f}%",
                "Mean Bloom Score (1-6)": round(avg_b, 2),
                "Mean Socratic Score (1-5)": round(avg_s, 2)
            })
        df_summary = pd.DataFrame(summary_rows)
        st.table(df_summary)

        # Plot Comparison Bar Chart
        fig, ax = plt.subplots(figsize=(7, 3.8))
        systems = df_summary["System"]
        x = range(len(systems))
        width = 0.35

        ax.bar([i - width/2 for i in x], df_summary["Mean Bloom Score (1-6)"], width, label="Mean Bloom Scale (1-6)", color="#2b5c8f")
        ax.bar([i + width/2 for i in x], df_summary["Mean Socratic Score (1-5)"], width, label="Mean Socratic Score (1-5)", color="#2e8b57")

        ax.set_ylabel("Average Rubric Score")
        ax.set_title("Critical-Thinking & Socratic Quality: Baseline vs. Proposed System")
        ax.set_xticks(list(x))
        ax.set_xticklabels(systems)
        ax.set_ylim(0, 6.8)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("#### Detailed Question-by-Question Comparison Table")
        st.dataframe(df_bench, width="stretch")

        st.download_button(
            label="Download Chapter 4 Benchmark Results (CSV)",
            data=df_bench.to_csv(index=False).encode("utf-8"),
            file_name="chapter4_benchmark_results.csv",
            mime="text/csv"
        )