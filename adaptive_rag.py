import os
# 1. Setup API Keys
os.environ["COHERE_API_KEY"] = "your_cohere_api_key"
os.environ["TAVILY_API_KEY"] = "your_tavily_api_key"    

# 2. Setup Web Search Tool (Tavily)
# Fixed typo: 'taviily_search' -> 'tavily_search'
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.pydantic_v1 import BaseModel, Field

internet_search = TavilySearchResults()
internet_search.name = "internet_search"
internet_search.description = "Use this for real-time news or general info NOT related to Indian Income Tax."

class TavilySearchInput(BaseModel):
    # Defining schema so the LLM knows exactly how to pass the string argument
    query: str = Field(description="Query to search internet with")

internet_search.args_schema = TavilySearchInput 

# 3. Setup RAG (Vectorstore)
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter # Fixed class name
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import Chroma

embedding_model = CohereEmbeddings()
loader = PyMuPDFLoader("/content/sample.pdf")
documents = loader.load()

# Splitting text into chunks so the LLM can process small, relevant snippets
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
doc_splits = text_splitter.split_documents(documents) # Fixed method name

# Creating the vector database (Chroma)
vectorstore = Chroma.from_documents(
    persist_directory="/content/vector",
    documents=doc_splits,
    embedding=embedding_model
)
# vectorstore.persist() is deprecated in newer Chroma versions; it auto-persists.

# 4. Create the Retriever Tool
# This turns your PDF search into a "Function" the AI can choose to call
from langchain.tools.retriever import create_retriever_tool

retriever_tool = create_retriever_tool(
    retriever=vectorstore.as_retriever(),
    name="vectorstore_search",
    description="USE THIS ONLY for Income Tax of India New and Old Regime Rules."
)

# 5. Building the ReAct Agent
# Fixed typo: 'langchian_cohere' -> 'langchain_cohere'
from langchain_cohere.chat_models import ChatCohere
from langchain_core.prompts import ChatPromptTemplate
from langchain_cohere.react_multi_hop.agent import create_cohere_react_agent
from langchain.agents import AgentExecutor

chat = ChatCohere(model="command-r-plus", temperature=0.3)

# The Preamble is the "Brain" of Adaptive RAG. 
# It tells the LLM the logic for choosing tools.
preamble = """
You are an expert. 
- If the user asks about Indian Income Tax (Old/New regimes), use 'vectorstore_search'.
- If the user asks about anything else (e.g., elections, news), use 'internet_search'.
"""

# Cohere's React Agent usually expects specific prompt variables
prompt = ChatPromptTemplate.from_template("{input}")

agent = create_cohere_react_agent(
    llm=chat,
    tools=[retriever_tool, internet_search],
    prompt=prompt
)

# 6. Execution
# Fixed double comma in tools list
agent_executor = AgentExecutor(
    agent=agent,
    tools=[retriever_tool, internet_search],
    verbose=True
)

# Fixed missing comma and dict structure in invoke
output = agent_executor.invoke(
    {
        "input": "What is the general election schedule of India 2024?",
        "preamble": preamble
    }
)

print(output["output"])
