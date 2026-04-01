A multi-agent autonomous research system that performs topic planning, academic web search, semantic filtering, RAG-based writing, editorial refinement, citation formatting, PDF generation, and automated evaluation using LangGraph and NVIDIA LLMs.


Search & scraping: scraper.py
Embeddings + paragraph selection: app.py, vector_score.py
LangGraph pipeline: research_graph.py
LLM agents: planner, knowledge, writer, critic, citation
PDF generation: pdf_generator.py
Paper evaluation: score.py
Config & dependencies: langgraph.json, langgraph.yaml, requirements.txt

Pipeline:
Topic
  ↓
Planner → Search → Scrape → Knowledge → Writer → Critic → Citations
  ↓
PDF + Score

