# from langchain_nvidia_ai_endpoints import ChatNVIDIA
# import os
# import requests
# from bs4 import BeautifulSoup
# from datetime import datetime
# from dotenv import load_dotenv
# load_dotenv()

# llm = ChatNVIDIA(
#     model="meta/llama3-70b-instruct",
#     api_key=os.getenv("NVIDIA_API_KEY"),
#     temperature=0.3,
#     max_tokens=4086
# )

# from sklearn.metrics.pairwise import cosine_similarity
# import numpy as np


# def get_section_research(section, paragraph_embeddings, embedder, top_k=10):
#     if not section.strip():
#         return []
#     section_emb = embedder.embed_query(section)

#     scored = []

#     for para_text, para_emb in paragraph_embeddings:

#         if not para_text or not para_text.strip():
#             continue

#         score = cosine_similarity(
#             [section_emb],
#             [para_emb]
#         )[0][0]

#         scored.append((score, para_text))

#     scored.sort(reverse=True)

#     return "\n".join([p for _, p in scored[:top_k]])

# # -------------------------
# # Planner Agent
# # -------------------------

# # from langchain_nvidia_ai_endpoints import ChatNVIDIA
# # import os
# # from dotenv import load_dotenv
# # load_dotenv()

# # llm = ChatNVIDIA(
# #     model="meta/llama3-70b-instruct",
# #     api_key=os.getenv("NVIDIA_API_KEY"),
# #     temperature=0.3,
# #     max_tokens=4096
# # )

# # -------------------------
# # Planner Agent
# # -------------------------

# def planner_agent(topic):

#     prompt = f"""
# Create a detailed academic research paper outline for the topic:

# {topic}

# Requirements:
# - 15 to 20 sections
# - academic structure
# - include introduction and conclusion
# - return sections as numbered list
# """

#     return llm.invoke(prompt).content

# def parse_sections(outline):

#     sections = []

#     for line in outline.split("\n"):

#         line = line.strip()

#         if not line:
#             continue

#         # remove numbering
#         line = line.split(".",1)[-1].strip()

#         sections.append(line)

#     return sections
# # # -------------------------
# # # Knowledge Synthesizer
# # # -------------------------

# # def knowledge_agent(research_data):

# #     prompt = f"""
# # Summarize and structure the following research information.

# # {research_data}

# # Extract key insights and organize knowledge.
# # """

# #     return llm.invoke(prompt).content


# # # -------------------------
# # # Section Writer
# # # -------------------------

# # def writer_agent(topic, research):

# #     prompt = f"""
# # You are an academic research writer.

# # Using the research information below, write a complete research paper.

# # Topic:
# # {topic}

# # Research Material:
# # {research}

# # Structure:

# # Title

# # Abstract (150-200 words)

# # 1. Introduction
# # 2. Background and History
# # 3. Key Concepts
# # 4. Current Technologies and Trends
# # 5. Economic and Social Impact
# # 6. Challenges and Limitations
# # 7. Future Directions
# # 8. Conclusion

# # Requirements:
# # - Academic tone
# # - No reviewer comments
# # - No meta commentary
# # - Write as a finished research paper
# # - Very detailed explanation
# # """

# #     return llm.invoke(prompt).content


# # # -------------------------
# # # Critic Agent
# # # -------------------------
# # def critic_agent(report):

# #     prompt = f"""
# # You are an academic editor.

# # Improve the following research paper.

# # Tasks:
# # - Fix grammar and clarity
# # - Improve academic tone
# # - Improve structure and flow
# # - Expand explanations if needed
# # - Keep the same headings

# # IMPORTANT:
# # - Do NOT write reviewer comments
# # - Do NOT add feedback
# # - Return only the improved research paper

# # Research Paper:
# # {report}
# # """

# #     return llm.invoke(prompt).content

# # # -------------------------
# # # Citation Agent
# # # -------------------------

# # def citation_agent(urls):

# #     url_list = "\n".join(urls)

# #     prompt = f"""
# # You are an academic assistant.

# # Convert the following URLs into academic references.

# # URLs:
# # {url_list}

# # Rules:
# # - Generate citations in APA format
# # - One citation per line
# # - Use information from the URL if possible
# # """

# #     return llm.invoke(prompt).content


# # -------------------------
# # Knowledge Synthesizer
# # -------------------------

# def knowledge_agent(research_data):

#     research_data = research_data[:8000]

#     prompt = f"""
# You are a research analyst.

# Summarize and structure the following research material.

# Research:
# {research_data}

# Tasks:
# - Extract key insights
# - Identify important themes
# - Preserve technical details
# """

#     return llm.invoke(prompt).content

# # -------------------------
# # Section Writer
# # -------------------------

# from concurrent.futures import ThreadPoolExecutor, as_completed
# from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

# embedder = NVIDIAEmbeddings(
#     model="nvidia/nv-embedqa-e5-v5"
# )

# # build once
# def build_paragraph_embeddings(paragraphs, embedder):
#     paragraph_embeddings = []

#     for p in paragraphs:
#         if not p or not p.strip():
#             continue

#         emb = embedder.embed_query(p)
#         paragraph_embeddings.append((p, emb))

#     return paragraph_embeddings
# def writer_agent(topic, sections, paragraph_embeddings):

#     paper = f"# {topic}\n\n"
#     results = {}

#     def process_section(section):

#         section_research = get_section_research(
#             section,
#             paragraph_embeddings,
#             embedder
#         )

#         prompt = f"""
# You are an academic research writer.

# Topic: {topic}

# Section: {section}

# Research Material:
# {section_research}

# Strict Rules:
# - Use ONLY the research material provided
# - Do NOT repeat ideas from other sections
# - Do NOT rewrite introduction or conclusion
# - Avoid repeating previously explained concepts
# - Write academically
# - 900-1100 words
# - Use subheadings if needed
# - No references
# """

#         text = llm.invoke(prompt).content
#         return section, text

#     from concurrent.futures import ThreadPoolExecutor, as_completed

#     with ThreadPoolExecutor(max_workers=2) as executor:
#         futures = [executor.submit(process_section, s) for s in sections]

#         for future in as_completed(futures):
#             section, text = future.result()
#             results[section] = text

#     for section in sections:
#         paper += f"\n\n## {section}\n\n{results[section]}\n"

#     return paper


# def citation_agent(urls):

#     citations = "\n".join(urls)

#     prompt = f"""
# Convert these URLs into academic references.

# URLs:
# {citations}

# Format:
# APA style references.
# """

#     return llm.invoke(prompt).content
# # -------------------------
# # Critic Agent
# # -------------------------
# # def critic_agent(report):

# #     max_chunk_size = 6000   # safe size under 8192 context
# #     chunks = []

# #     # split report into chunks
# #     for i in range(0, len(report), max_chunk_size):
# #         chunks.append(report[i:i + max_chunk_size])

# #     improved_chunks = []

# #     for chunk in chunks:

# #         prompt = f"""
# # You are an academic editor.

# # Improve the following research paper section.

# # Tasks:
# # - Fix grammar and clarity
# # - Improve academic tone
# # - Improve structure
# # - Expand explanations slightly

# # IMPORTANT:
# # Return only the improved text.

# # Section:
# # {chunk}
# # """

# #         improved = llm.invoke(prompt).content
# #         improved_chunks.append(improved)

# #     return "\n\n".join(improved_chunks)
# def critic_agent(section):

#     prompt = f"""
# You are an academic reviewer.

# Improve the following section for:
# - clarity
# - grammar
# - academic tone

# Rules:
# - Do NOT add explanations
# - Do NOT say "Here is the improved text"
# - Return ONLY the improved section

# Section:
# {section}
# """

#     return llm.invoke(prompt).content
# # # -------------------------
# # # Citation Agent
# # # -------------------------

# # # def citation_agent(urls):

# # #     prompt = f"""
# # # Generate academic citations for these sources:

# # # {urls}

# # # Return APA format references.
# # # """

# # #     return llm.invoke(prompt).content


# # def citation_agent(urls):

# #     if not urls:
# #         return "No references available."

# #     url_text = "\n".join(urls[:10])

# #     prompt = f"""
# # Generate APA format academic references for the following URLs.

# # URLs:
# # {url_text}

# # Rules:
# # - APA format
# # - One reference per line
# # - No explanation
# # """

# #     return llm.invoke(prompt).content


# agents.py
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
import os
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

load_dotenv()

# ---------------------------
# LLM Setup
# ---------------------------
llm = ChatNVIDIA(
    model="meta/llama-3.3-70b-instruct",
    api_key=os.getenv("NVIDIA_API_KEY"),
    temperature=0.3,
    max_tokens=8192   # max allowed — writer outputs ~2000 words per subsection
)
embedder = NVIDIAEmbeddings(
    model="nvidia/nv-embedqa-e5-v5",
    api_key=os.getenv("NVIDIA_API_KEY")
)

from sklearn.metrics.pairwise import cosine_similarity

def get_relevant_paragraphs(query, paragraph_embeddings, embedder, top_k=15):

    if not paragraph_embeddings:
        return ""
    # ✅ Guard: skip embedding if query is empty
    if not query or not query.strip():
        return ""

    query_emb = embedder.embed_query(query)

    scored = []

    for item in paragraph_embeddings:

        # ✅ handle unexpected formats safely
        if not isinstance(item, tuple) or len(item) != 2:
            continue

        para, emb = item

        score = cosine_similarity([query_emb], [emb])[0][0]
        scored.append((score, para))

    scored.sort(reverse=True)

    return "\n".join([p for _, p in scored[:top_k]])

def generate_subsections(topic, section, section_number):

    if not section or not section.strip():
        return [(f"{section_number}.1", section)]

    prompt = f"""
You are an academic research planner.

Topic: {topic}
Section: {section}

Generate EXACTLY 2 specific, non-overlapping subsection titles.

Rules:
- Each must be distinct and directly relevant to the section
- No generic names like "Overview" or "Introduction"
- Return ONLY a numbered list with exactly 2 items:
  1. First subsection title
  2. Second subsection title
- No explanation, no extra text, nothing else
"""

    try:
        result = llm.invoke(prompt).content.strip()
    except Exception as e:
        print(f"  ⚠️ generate_subsections failed for '{section}': {e}")
        return [(f"{section_number}.1", section)]

    subsections = []
    seen = set()
    counter = 1

    for line in result.split("\n"):
        line = line.strip()
        if not line:
            continue
        cleaned = re.split(r'^\d+[\.\)]\s*', line)[-1].strip().strip("*").strip()
        if not cleaned:
            continue
        normalized = cleaned.lower()
        if normalized not in seen:
            seen.add(normalized)
            subsections.append((f"{section_number}.{counter}", cleaned))
            counter += 1
        if counter > 2:
            break

    if not subsections:
        return [(f"{section_number}.1", section)]

    return subsections
# ---------------------------
# Planner Agent
# ---------------------------
def planner_agent(topic):

    prompt = f"""
Create a detailed academic research paper outline for the topic:
{topic}

Requirements:
- 20 to 25 sections
- comprehensive academic structure
- include abstract, introduction, multiple body sections, and conclusion
- each section must cover a distinct, non-overlapping aspect of the topic
- return sections as a numbered list only — no explanation
- no duplicate or overlapping section names
"""
    return llm.invoke(prompt).content

# ---------------------------
# Knowledge Agent
# ---------------------------
def knowledge_agent(research_text: str) -> str:
    """
    Process aggregated research text and summarize/structure it
    for use in writer_node.
    """
    prompt = f"""
You are an academic research assistant.

Organize and summarize the following research content for a detailed paper on the topic:

{research_text}

Return well-structured paragraphs, keeping technical detail intact.
"""
    result = llm.invoke(prompt)
    return result.content.strip()

# ---------------------------
# Writer Agent
# ---------------------------
def writer_agent(topic: str, headings: list, paragraph_embeddings) -> str:

    results = {}

    def process_section(args):
        section_index, section = args
        section_number = section_index + 1

        if not section or not section.strip():
            return section, ""

        print("➡️ Processing section:", section)

        # ── Special case: Abstract is a single unnumbered paragraph, no subsections ──
        if section.strip().lower() == "abstract":
            context = get_relevant_paragraphs(section, paragraph_embeddings, embedder, top_k=10)
            context = context[:3000]
            prompt = f"""
You are an academic research writer.

Write a single Abstract paragraph for a research paper on: {topic}

Research Material:
{context}

Requirements:
- Single continuous paragraph, 150-250 words
- Academic tone
- Summarise purpose, methodology, key findings, and conclusions
- No headings, no subheadings, no numbered lists
- Return ONLY the paragraph text, nothing else
"""
            try:
                result = llm.invoke(prompt).content.strip()
            except Exception as e:
                print(f"  ⚠️ Abstract generation failed: {e}")
                result = "Abstract not available."
            return section, f"## {section_number}. {section}\n\n{result}"

        # ── Regular sections: generate 2 subsections ─────────────────────────
        subsections = generate_subsections(topic, section, section_number)
        print(f"   📋 {len(subsections)} subsections for section {section_number}: {[s[0] for s in subsections]}")

        context = get_relevant_paragraphs(section, paragraph_embeddings, embedder, top_k=15)
        context = context[:4000]

        if not context:
            print("⚠️ EMPTY CONTEXT for:", section)

        full_text = ""

        for sub_number, sub_title in subsections:
            if not sub_title or not sub_title.strip():
                continue

            print(f"   ➤ Subsection: {sub_number} {sub_title}")

            prompt = f"""
You are an academic research writer.

Topic: {topic}
Section: {section_number}. {section}
Subsection: {sub_number} {sub_title}

Research Material:
{context}

Requirements:
- Write 1000-1200 words
- Deep technical explanation with examples and case studies
- Academic tone, no references section

OUTPUT FORMAT — use this EXACT structure, preserving the heading:

### {sub_number} {sub_title}

Write 2-3 introductory paragraphs here.

**[First Bold Subheading]**

Write 2-3 paragraphs of explanation. Use numbered lists where appropriate:
1. Item one — explanation
2. Item two — explanation

**[Second Bold Subheading]**

Write 2-3 detailed paragraphs here.

**[Third Bold Subheading]**

Write 2-3 paragraphs with examples or real-world implications.

STRICT RULES:
- The VERY FIRST LINE must be: ### {sub_number} {sub_title}
- Sub-topics use **Bold** style only — no #### headings
- No bullet points — numbered lists or plain paragraphs only
"""
            try:
                result = llm.invoke(prompt).content
            except Exception as e:
                print(f"  ⚠️ LLM error on subsection {sub_number} '{sub_title}': {e}")
                result = f"Content generation failed for this subsection."

            # Always guarantee ### heading is present as first line
            result = result.strip()
            if not result.startswith("###"):
                result = f"### {sub_number} {sub_title}\n\n{result}"

            full_text += f"\n\n{result}"

        return section, f"## {section_number}. {section}\n\n{full_text.strip()}"

    indexed_headings = list(enumerate(headings))

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(process_section, item): item for item in indexed_headings}

        for future in as_completed(futures):
            try:
                section, text = future.result()
                if section and text:
                    results[section] = text
            except Exception as e:
                print(f"  ⚠️ Section future error: {e}")

    seen = set()
    ordered_results = []
    for section in headings:
        if section in results and section not in seen:
            seen.add(section)
            ordered_results.append(results[section])

    return "\n\n".join(ordered_results)
# ---------------------------
# Critic Agent
# ---------------------------
def critic_agent(text: str) -> str:
    """
    Improve a section chunk by chunk (one ### subsection at a time).

    ROOT CAUSE OF MISSING .2 SUBSECTIONS:
    The LLM rewrites the text but frequently drops ### headings from its output.
    When the heading is gone the PDF generator cannot find the subsection, so
    only the first subsection (whose heading survived) appears in the PDF.

    Fix: after the LLM rewrites each chunk, we re-inject the original ### heading
    if the LLM removed it.
    """
    if not text or not text.strip():
        return text

    # Split on ### subsection boundaries
    parts = re.split(r'(?=\n### )', text)
    parts = [p for p in parts if p.strip()]

    # Separate ## section header from ### subsection parts
    header = ""
    subsection_parts = []
    for p in parts:
        stripped = p.strip()
        if stripped.startswith("##") and not stripped.startswith("###"):
            header = p
        else:
            subsection_parts.append(p)

    if not subsection_parts:
        # No subsections — improve whole text as one safe chunk
        subsection_parts = [text[:5000]]
        header = ""

    improved = []
    for chunk in subsection_parts:
        chunk = chunk.strip()

        # Extract the ### heading from this chunk BEFORE sending to LLM
        original_heading = ""
        heading_match = re.match(r'^(###\s+.+?)$', chunk, re.MULTILINE)
        if heading_match:
            original_heading = heading_match.group(1).strip()

        safe_chunk = chunk[:5000]
        prompt = f"""
You are an academic editor.
Improve the following subsection for clarity, grammar, and academic tone.

CRITICAL RULE: You MUST preserve the first line exactly as-is (it is the section heading).
Return ONLY the improved text — no commentary, no preamble, no extra headings.

{safe_chunk}
"""
        try:
            result = llm.invoke(prompt).content.strip()
        except Exception as e:
            print(f"  ⚠️ critic_agent chunk error: {e}")
            result = chunk   # keep original on failure

        # Re-inject the ### heading if the LLM dropped it
        if original_heading and not result.startswith("###"):
            result = f"{original_heading}\n\n{result}"

        improved.append(result)

    body = "\n\n".join(improved)
    return f"{header}\n\n{body}".strip() if header else body

# ---------------------------
# Citation Agent
# ---------------------------
def citation_agent(urls: list) -> str:
    """
    Generate formatted references from a list of URLs.
    Filters out junk/non-academic URLs before formatting.
    """
    if not urls:
        return ""

    # ── Filter out known junk/non-academic domains ────────────────────────────
    JUNK_DOMAINS = [
        "zhihu.com", "quora.com", "reddit.com", "twitter.com",
        "facebook.com", "instagram.com", "youtube.com", "tiktok.com",
        "pinterest.com", "weibo.com", "baidu.com", "sina.com",
        "163.com", "sohu.com", "wikipedia.org",
    ]
    filtered = [u for u in urls if not any(d in u for d in JUNK_DOMAINS)]

    # Fall back to all URLs only if filtering removed everything
    if not filtered:
        print("⚠️ All URLs were junk domains — using unfiltered list as fallback")
        filtered = urls

    print(f"📚 Citing {len(filtered)} URLs (filtered from {len(urls)})")

    # Format URLs as a numbered list so the LLM reads them cleanly
    url_list = "\n".join(f"{i+1}. {url}" for i, url in enumerate(filtered))

    prompt = f"""
You are an academic reference formatter.

Generate an IEEE-style reference list from the following URLs.

STRICT RULES:
- Each reference MUST start on a new line
- Format: [N] Author(s) or Organization, "Title," [Online]. Available: URL. [Accessed: year]
- If author is unknown, use the website/organization name
- One reference per line — do NOT merge multiple references on the same line
- Do NOT add any intro text, headings, or explanation — output ONLY the numbered references

URLs:
{url_list}
"""
    result = llm.invoke(prompt)
    return result.content.strip()

# ---------------------------
# Utility: Build Paragraph Embeddings
# ---------------------------
def build_paragraph_embeddings(text: str, embedder):

    # ✅ deduplicate paragraphs before embedding
    seen_paras = set()
    paragraphs = []
    for p in text.split("\n"):
        p = p.strip()
        if p and p not in seen_paras:
            seen_paras.add(p)
            paragraphs.append(p)

    embeddings = []
    for para in paragraphs:
        if not para:
            continue
        emb = embedder.embed_query(para)
        embeddings.append((para, emb))

    return embeddings