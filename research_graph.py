# # from duckduckgo_search import DDGS
# # from scraper import scrape_url
# # from langchain_nvidia_ai_endpoints import ChatNVIDIA
# # import os
# # from dotenv import load_dotenv

# # load_dotenv()

# # llm = ChatNVIDIA(
# #     model="meta/llama-3.3-70b-instruct",
# #     api_key=os.getenv("NVIDIA_API_KEY"),
# #     temperature=0.3
# # )

# # def search_web(topic):

# #     urls = []

# #     with DDGS() as ddgs:
# #         results = ddgs.text(topic, max_results=10)

# #         for r in results:
# #             urls.append(r["href"])

# #     return urls


# # def collect_research(topic):

# #     urls = search_web(topic)

# #     documents = []

# #     for url in urls:
# #         content = scrape_url(url)

# #         if content:
# #             documents.append(content)

# #     return "\n".join(documents)


# # def generate_outline(topic):

# #     prompt = f"""
# # Create a detailed research paper outline for the topic:

# # {topic}

# # The outline must contain:

# # Abstract
# # Introduction
# # Background
# # Literature Review
# # Methodology
# # Applications
# # Case Studies
# # Advantages
# # Challenges
# # Future Work
# # Conclusion
# # References
# # """

# #     return llm.invoke(prompt).content


# # def generate_research(topic, content):

# #     prompt = f"""
# # You are a professional academic researcher.

# # Write a VERY DETAILED research paper.

# # Topic:
# # {topic}

# # Use the following research material:

# # {content}

# # Requirements:
# # - 25 to 30 pages equivalent
# # - Academic writing style
# # - Include sections
# # - Add detailed explanations
# # - Add examples
# # - Add case studies
# # - Add technical insights
# # - Write like IEEE research paper
# # """

# #     result = llm.invoke(prompt)

# #     return result.content




# # ----------------------------------------------------------------------


# # from langchain_nvidia_ai_endpoints import ChatNVIDIA
# # from dotenv import load_dotenv
# # import os
# # from scraper import search_urls, scrape_content
# # import re

# # load_dotenv()


# # def _clean_headings(text: str) -> str:
# #     """Make all headings bold and remove duplicate section titles, especially Conclusion and References if not at end."""
# #     seen = set()
# #     lines = []
# #     heading_re = re.compile(r'^(#{1,6})\s*(.*)')
# #     conclusion_found = False
# #     references_found = False
# #     for line in text.splitlines():
# #         m = heading_re.match(line)
# #         if m:
# #             level, title = m.groups()
# #             title_stripped = title.strip().strip('*')
# #             key = title_stripped.lower()
# #             if key == 'conclusion':
# #                 if conclusion_found:
# #                     continue  # skip duplicate
# #                 conclusion_found = True
# #             elif key == 'references':
# #                 if references_found:
# #                     continue  # skip duplicate
# #                 references_found = True
# #             elif key in seen:
# #                 continue
# #             seen.add(key)
# #             line = f"{level} **{title_stripped}**"
# #         lines.append(line)
# #     return "\n".join(lines)


# # def _truncate_to_page_limit(text: str, max_words: int = 25000) -> str:
# #     """Truncate text to max 50 pages (~25,000 words)."""
# #     words = text.split()
# #     if len(words) <= max_words:
# #         return text
# #     truncated = " ".join(words[:max_words])
# #     return truncated + "\n\n[Paper truncated to meet 50-page limit]"


# # llm = ChatNVIDIA(
# #     model="meta/llama3-70b-instruct",
# #     temperature=0.3,
# #     max_tokens=4096
# # )


# # def collect_research(topic):
# #     urls = search_urls(topic)

# #     research_data = []
# #     for url in urls:
# #         content = scrape_content(url)
# #         if content:
# #             research_data.append(content)

# #     return research_data



# # def generate_outline(topic):

# #     prompt = f"""
# # Create a detailed academic research paper outline for the topic:

# # {topic}

# # Requirements:
# # - Generate 8–10 major sections (do NOT include Conclusion or References in this list)
# # - Each section should represent a research paper heading
# # - Suitable for exactly 30-35 pages
# # - Avoid repeating any heading name
# # - Return only the headings in a numbered list, one per line
# # """

# #     result = llm.invoke(prompt)
# #     sections = result.content.split("\n")
# #     cleaned = []
# #     seen = set()
# #     for s in sections:
# #         s = s.strip()
# #         if not s:
# #             continue
# #         # remove leading numbers and punctuation
# #         s = re.sub(r"^\d+\.?\s*", "", s)
# #         key = s.lower()
# #         if key in seen or key in ("conclusion", "references"):
# #             continue
# #         seen.add(key)
# #         cleaned.append(s)
# #     return cleaned


# # def generate_section(topic, section, research_data):

# #     prompt = f"""
# # Write a detailed academic research paper section.

# # Topic: {topic}

# # Section: {section}

# # Context information:
# # {research_data}

# # Requirements:
# # - Write 1200–1500 words for this section
# # - Academic research style
# # - Include explanations, examples
# # - Use **bold** subheadings where appropriate
# # - Do NOT add a Conclusion or References subsection in the middle of the paper
# # """

# #     result = llm.invoke(prompt)
# #     return result.content


# # def generate_research(topic, research_data):

# #     outline = generate_outline(topic)
# #     paper = f"# {topic}\n\n"

# #     for section in outline:
# #         print("Generating:", section)
# #         content = generate_section(topic, section, research_data)
# #         paper += f"\n\n## {section}\n\n{content}\n"

# #     # add conclusion and references exactly once
# #     paper += "\n\n## **Conclusion**\n\n"
# #     conclusion_prompt = f"Write a concise conclusion for the research paper on {topic}, summarizing key findings and insights."
# #     conclusion = llm.invoke(conclusion_prompt).content
# #     paper += conclusion + "\n\n"
# #     paper += "## **References**\n\n"
# #     references_prompt = f"Generate a properly formatted reference list for the research paper on {topic} based on the content."
# #     references = llm.invoke(references_prompt).content
# #     paper += references + "\n"

# #     # clean duplicates and format all headings as bold
# #     paper = _clean_headings(paper)

# #     # enforce 30-page max limit
# #     paper = _truncate_to_page_limit(paper, max_words=15000)

# #     return paper



# from langgraph.graph import StateGraph, END
# from typing import TypedDict, List
# from agents import build_paragraph_embeddings,planner_agent, knowledge_agent,writer_agent, critic_agent, citation_agent
# from scraper import search_urls,scrape_relevant_paragraphs
# # from tools import search_tool
# from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
# import os
# from dotenv import load_dotenv
# load_dotenv()
# embedder = NVIDIAEmbeddings(
#     model="nvidia/nv-embedqa-e5-v5",
#     api_key=os.getenv("NVIDIA_API_KEY")
# )

# class ResearchState(TypedDict):

#     topic: str
#     plan: str
#     urls: List[str]
#     documents: List[dict]
#     scraped: List[str]
#     research: str
#     report: str
#     final_report: str  

# # ----------------
# # Planner Node
# # ----------------

# def planner_node(state):

#     plan = planner_agent(state["topic"])

#     return {"plan": plan}


# # ----------------
# # Search Node
# # ----------------

# def search_node(state):

#     urls = search_urls(state["topic"])

#     return {"urls": urls}


# # ----------------
# # Scrape Node
# # ----------------
    
# # def scrape_node(state):

# #     urls = state["urls"]
# #     topic = state["topic"]

# #     # scrape only relevant paragraphs using cosine similarity
# #     content = collect_relevant_paragraphs(urls, topic)
# #     content = content[:30]  

# #     return {"scraped": content}

# def scrape_node(state):

#     topic = state["topic"]
#     urls = state["urls"][:10]   # limit sources

#     docs = []

#     for url in urls:

#         doc = scrape_relevant_paragraphs(url, topic,embedder)

#         if doc:
#             docs.append(doc)

#     return {
#         "documents": docs
#     }


# # ----------------
# # Knowledge Node
# # ----------------
# from itertools import chain

# def knowledge_node(urls, topic, embedder, knowledge_agent):
#     """
#     Scrape content from multiple URLs, embed paragraphs, and pass them to knowledge_agent.

#     Args:
#         urls (list): List of URLs to scrape.
#         topic (str): The research topic.
#         embedder: NVIDIAEmbeddings instance for paragraph embeddings.
#         knowledge_agent: Function that processes concatenated text.

#     Returns:
#         str: Output from knowledge_agent.
#     """
#     from research_graph import scrape_relevant_paragraphs  # import here to avoid circular issues

#     all_contents = []

#     for url in urls:
#         # scrape_relevant_paragraphs expects embedder now
#         content = scrape_relevant_paragraphs(url, topic, embedder)
#         all_contents.append(content)

#     # flatten in case some content items are lists
#     flattened_contents = list(chain.from_iterable(
#         c if isinstance(c, list) else [c] for c in all_contents
#     ))

#     # ensure all items are strings
#     flattened_contents = [str(c) for c in flattened_contents]

#     # join into a single string
#     combined_text = "\n".join(flattened_contents)

#     # pass to knowledge_agent
#     research = knowledge_agent(combined_text)

#     return research


# #---------------------------------------------
# def parse_sections(outline):

#     sections = []

#     for line in outline.split("\n"):

#         line = line.strip()

#         if not line:
#             continue

#         line = line.split(".",1)[-1].strip()

#         sections.append(line)

#     return sections
# # ----------------
# # Writer Node
# # ----------------

# def writer_node(state):

#     topic = state["topic"]
#     plan = state["plan"]
#     research = state["research"]

#     sections = parse_sections(plan)

#     # build embeddings here
#     paragraph_embeddings = build_paragraph_embeddings(research, embedder)

#     paper = writer_agent(topic, sections, paragraph_embeddings)

#     return {"report": paper}


# # ----------------
# # Critic Node
# # ----------------

# # def critic_node(state):

# #     report = state["report"]

# #     improved_report = critic_agent(report)

# #     return {"report": improved_report}
# import re

# def split_sections(text):

#     # split on markdown headings like ## Section
#     sections = re.split(r'(?=\n## )', text)

#     sections = [s.strip() for s in sections if s.strip()]

#     return sections

# def critic_node(state):

#     report = state["report"]

#     sections = split_sections(report)

#     improved_sections = []

#     for sec in sections:

#         # safety token limit
#         sec = sec[:6000]

#         improved = critic_agent(sec)

#         improved_sections.append(improved)

#     final_report = "\n\n".join(improved_sections)

#     return {"report": final_report}

# # ----------------
# # Citation Node
# # ----------------


# def citation_node(state):

#     report = state["report"]
#     urls = state.get("urls", [])[:10]

#     if not urls:
#         return {"final_report": report}

#     citations = citation_agent(urls)

#     final_report = report + "\n\n## References\n\n" + citations

#     return {"final_report": final_report}

# # ----------------
# # Build Graph
# # ----------------

# def build_graph():

#     workflow = StateGraph(ResearchState)

#     workflow.add_node("planner", planner_node)
#     workflow.add_node("search", search_node)
#     workflow.add_node("scrape", scrape_node)
#     workflow.add_node("knowledge", knowledge_node)
#     workflow.add_node("writer", writer_node)
#     workflow.add_node("critic", critic_node)
#     workflow.add_node("citations", citation_node)

#     workflow.set_entry_point("planner")

#     workflow.add_edge("planner", "search")
#     workflow.add_edge("search", "scrape")
#     workflow.add_edge("scrape", "knowledge")
#     workflow.add_edge("knowledge", "writer")
#     workflow.add_edge("writer", "critic")
#     workflow.add_edge("critic", "citations")
#     workflow.add_edge("citations", END)
#     graph = workflow.compile()

#     return workflow.compile()


# def run_research(topic):

#     graph = build_graph()

#     result = graph.invoke({"topic": topic})

#     return result








# research_graph.py
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from agents import build_paragraph_embeddings, planner_agent, knowledge_agent, writer_agent, critic_agent, citation_agent
from scraper import search_urls, scrape_relevant_paragraphs, scrape_urls_parallel
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
import os
from dotenv import load_dotenv
import re
from itertools import chain

load_dotenv()

# Initialize embedder globally
embedder = NVIDIAEmbeddings(
    model="nvidia/nv-embedqa-e5-v5",
    api_key=os.getenv("NVIDIA_API_KEY")
)

# -------------------------
# TypedDict for State
# -------------------------
class ResearchState(TypedDict, total=False):
    topic: str
    plan: str
    urls: List[str]           # all candidate URLs from search_node
    scraped_urls: List[str]   # only successfully scraped URLs — used for citations
    url_target: int           # decided dynamically by LLM
    documents: List[dict]
    scraped: List[str]
    research: str
    report: str
    final_report: str

# -------------------------
# Planner Node
# -------------------------
def planner_node(state):
    plan = planner_agent(state["topic"])
    return {"plan": plan}

# -------------------------
# Helper: LLM decides URL count
# -------------------------
def _decide_url_count(plan: str) -> int:
    """
    Ask the LLM how many URLs are needed to cover the plan well.
    Returns an integer clamped between 5 and 20.
    """
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    _llm = ChatNVIDIA(
        model="meta/llama-3.3-70b-instruct",
        api_key=os.getenv("NVIDIA_API_KEY"),
        temperature=0.0,
        max_tokens=16
    )
    prompt = f"""
You are a research planning assistant.

Given the following research paper outline, decide how many web sources
(URLs) are needed to gather enough information to write a thorough
80-150 page academic research paper.

Rules:
- Return ONLY a single integer, nothing else
- Minimum: 10
- Maximum: 20
- More sections or a complex topic needs more URLs
- Aim for 15-20 for most topics to ensure depth of coverage

Outline:
{plan[:2000]}
"""
    raw = _llm.invoke(prompt).content.strip()
    match = re.search(r'\d+', raw)
    count = int(match.group()) if match else 10
    return max(5, min(20, count))


# -------------------------
# Search Node  (adaptive)
# -------------------------
def search_node(state):
    topic = state["topic"]
    plan  = state.get("plan", "")

    needed = _decide_url_count(plan)
    print(f"🔎 LLM decided {needed} URLs are needed for this topic")

    # Fetch a few extra to account for scrape failures
    candidate_urls = search_urls(topic, max_results=needed + 5)
    return {"urls": candidate_urls, "url_target": needed}


# -------------------------
# Scrape Node  (adaptive + parallel)
# -------------------------
def scrape_node(state):
    topic      = state["topic"]
    urls       = state["urls"]
    url_target = state.get("url_target", 10)

    # Parallel scraping — much faster and collects more sources
    docs = scrape_urls_parallel(
        urls,
        topic,
        embedder,
        target=url_target,
        max_workers=5
    )

    # Store successfully scraped URLs under a separate key for citation_node
    scraped_urls = [doc["url"] for doc in docs if isinstance(doc, dict) and "url" in doc]
    print(f"🔗 Scraped URLs for citations ({len(scraped_urls)}): {scraped_urls[:5]}...")

    return {"documents": docs, "scraped_urls": scraped_urls}

# -------------------------
# Knowledge Node
# -------------------------
def knowledge_node(state):
    """
    Uses already scraped documents instead of scraping again.
    Documents are dicts with keys: title, url, content (list of paragraphs).
    """
    docs = state.get("documents", [])

    all_paragraphs = []
    for doc in docs:
        if isinstance(doc, dict):
            content = doc.get("content", [])
            if isinstance(content, list):
                all_paragraphs.extend(content)
            elif isinstance(content, str):
                all_paragraphs.append(content)
        elif isinstance(doc, str):
            all_paragraphs.append(doc)

    combined_text = "\n".join(all_paragraphs)
    research = knowledge_agent(combined_text)
    return {"research": research}
# -------------------------
# Writer Node
# -------------------------
def parse_sections(outline):

    sections = []
    seen = set()  # ✅ track seen section names

    for line in outline.split("\n"):
        line = line.strip()
        if not line:
            continue

        # remove numbering like "1." or "1)"
        line = re.split(r'^\d+[\.\)]\s*', line)[-1].strip()

        if not line:
            continue

        # ✅ skip duplicates (case-insensitive)
        normalized = line.lower()
        if normalized not in seen:
            seen.add(normalized)
            sections.append(line)

    return sections

def writer_node(state):

    topic = state["topic"]
    plan = state["plan"]
    research = state["research"]

    sections = parse_sections(plan)  # called only once

    print("✅ Sections generated:", len(sections))
    print("✅ Sections:", sections[:5])  # preview

    if not sections:
        print("⚠️ No sections generated")
        return {"report": "No sections generated."}

    paragraph_embeddings = build_paragraph_embeddings(research, embedder)

    paper = writer_agent(topic, sections, paragraph_embeddings)

    print("✅ Paper length:", len(paper) if paper else 0)
    print("✅ Paper preview:", paper[:500] if paper else "EMPTY")

    # 🔥 FIX: ensure not None
    if not paper:
        print("⚠️ Writer returned empty output")
        paper = "No content generated."

    return {"report": paper}

# -------------------------
# Critic Node
# -------------------------
def split_sections(text: str):

    if not text:
        return []

    sections = re.split(r'(?=\n## )', text)

    return [s.strip() for s in sections if s.strip()]

def critic_node(state):

    report = state.get("report")

    if not report:
        print("⚠️ Empty report received in critic_node")
        return {"report": "No content generated."}

    sections = split_sections(report)

    improved_sections = []

    for sec in sections:
        # REMOVED: sec = sec[:6000]  ← this was truncating .2 subsections away
        # critic_agent now handles chunking internally by ### boundary
        improved = critic_agent(sec)
        improved_sections.append(improved)

    final_report = "\n\n".join(improved_sections)

    return {"report": final_report}

# -------------------------
# Citation Node
# -------------------------
def citation_node(state):
    report = state["report"]

    # Priority 1: scraped_urls — set by scrape_node, only verified sources
    urls = state.get("scraped_urls", [])
    print(f"📎 scraped_urls in state: {urls}")

    # Priority 2: extract from documents directly
    if not urls:
        docs = state.get("documents", [])
        urls = [d["url"] for d in docs if isinstance(d, dict) and "url" in d]
        print(f"📎 Fallback — URLs from documents: {urls}")

    # Priority 3: use all candidate search URLs as a last resort
    if not urls:
        urls = state.get("urls", [])
        print(f"📎 Last resort — candidate URLs: {urls}")

    if not urls:
        print("⚠️ No URLs found anywhere in state — skipping citations")
        return {"final_report": "No references available."}

    print(f"📚 Generating citations for {len(urls)} URLs")
    citations = citation_agent(urls[:15])
    return {"final_report": citations}

# -------------------------
# Build Graph
# -------------------------
def build_graph():
    workflow = StateGraph(ResearchState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("search", search_node)
    workflow.add_node("scrape", scrape_node)
    workflow.add_node("knowledge", knowledge_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("citations", citation_node)

    workflow.set_entry_point("planner")

    workflow.add_edge("planner", "search")
    workflow.add_edge("search", "scrape")
    workflow.add_edge("scrape", "knowledge")
    workflow.add_edge("knowledge", "writer")
    workflow.add_edge("writer", "critic")
    workflow.add_edge("critic", "citations")
    workflow.add_edge("citations", END)

    return workflow.compile()

# -------------------------
# Run Research
# -------------------------
graph = build_graph()

def run_research(topic):
    result = graph.invoke({"topic": topic})
    return result