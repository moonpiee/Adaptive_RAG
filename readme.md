# Adaptive RAG with Cohere & LangChain

This project implements an Adaptive Retrieval-Augmented Generation (RAG) framework. It dynamically switches between a local vectorstore (specialized knowledge) and a web search engine (real-time data) based on the user's query complexity and topic.

## Overview
Adaptive RAG solves the limitation of static RAG systems by acting as a traffic controller. It evaluates whether a query can be answered using existing internal documents or if it requires a broader internet search, balancing efficiency with accuracy.

## Architecture & Logic Flow
The system uses the ReAct (Reason + Act) framework to "think" before choosing a tool.

```mermaid
graph TD
    A[User Query] --> B{Agent Logic / ReAct}
    B -->|Topic: Income Tax India| C[Vectorstore Retriever]
    B -->|Topic: General/Real-time| D[Tavily Web Search]
    C --> E[Document Snippets]
    D --> F[Internet Results]
    E --> G[Cohere Command-R+]
    F --> G
    G --> H[Final Adaptive Response]
```

## Key Features

* Dynamic Strategy: Transitions between single-step retrieval (local) and multi-step reasoning (web).
* ReAct Prompting: Simulates human-like reasoning traces to decide "what to do next."
* Dual-Tool Integration:
* Local: ChromaDB + PDF Loader for specialized Indian Income Tax rules.
   * Global: Tavily Search API for real-time events (e.g., Election schedules).

## Tools & Models

| Component | Technology |
|---|---|
| LLM | Cohere (Command-R+) |
| Orchestration | LangChain |
| Web Search | Tavily Search API |
| Vector DB | Chroma DB |
| Embeddings | Cohere Embeddings |
| Document Processing | PyMuPDF + RecursiveTextSplitter |

## Implementation Steps

   1. Environment Setup: Obtain API keys from Cohere and Tavily.
   2. Web Search Tool: Initialize TavilySearchResults with a Pydantic schema for strict input control.
   3. Local RAG Tool:
   * Load PDFs using PyMuPDFLoader.
      * Chunk text using RecursiveCharacterTextSplitter (1000 chars/200 overlap).
      * Store in Chroma vectorstore.
   4. Agent Creation: Build the create_cohere_react_agent using a custom Preamble.
   5. Execution: Use AgentExecutor to manage the "Reason-Act" loop.

##  Single-Step vs. Multi-Step RAG

| Feature | Single-Step RAG | Multi-Step (Adaptive) RAG |
|---|---|---|
| Complexity | Simple, direct queries. | Complex, multi-part reasoning. |
| Retrieval | One-time fetch. | Iterative search & refinement. |
| Example | "What is the capital of France?" | "How does the 2024 budget affect my tax slab?" |


### The "Brain" of the project: 

The Preamblepreamble = 
"""

You are an expert. 
- If the user asks about Indian Income Tax, use 'vectorstore_search'.
- If the user asks about general news or real-time events, use 'internet_search'.

"""
# Invoke the agentoutput = agent_executor.invoke({
    "input": "What is the general election schedule of India 2024?",
    "preamble": preamble
})

## Evaluation & Benefits

* Accuracy: Reduces hallucinations by providing the right source for the right topic.
* Efficiency: Doesn't waste web search credits on questions already answered in your local PDFs.
* Scalability: Easily add more tools (Calculators, SQL Databases) to the ReAct loop.

------------------------------
Source: Inspired by Analytics Vidhya - Advanced RAG Techniques. (link)<https://www.analyticsvidhya.com/blog/2024/05/advanced-rag-technique-langchain-react-and-cohere/>
------------------------------
