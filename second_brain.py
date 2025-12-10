# second_brain.py
import os
import asyncio
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from pydantic import BaseModel, Field

# --- LangChain/Google/RAG Imports ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.tools.retriever import create_retriever_tool # Used to wrap the RAG object
# from langchain.agents.toolkits.retriever import create_retriever_tool

# --- Project Specific Imports ---
from memory_tools import retrieve_user_memory, update_user_memory
# Ensure memory_tools.py is in the same directory!


# =================================================================
# 1. CONFIGURATION AND UTILITIES
# =================================================================

# Load environment variables (GOOGLE_API_KEY, LANGCHAIN_API_KEY, etc.)
load_dotenv()

# --- LLM Setup (Gemini-2.5-pro for reasoning/tool use) ---
LLM = ChatGoogleGenerativeAI(
    # model="gemini-2.5-pro",
    # model="gemini-2.5-flash",
    model="gemini-2.5-flash-lite", 
    temperature=0.1,
    request_options={"timeout": 60.0}
)

# --- RAG Tool Setup ---
CHROMA_PATH = ".chroma"
# EMBEDDING_MODEL = GoogleGenerativeAIEmbeddings(model="models/embedding-001") 
EMBEDDING_MODEL = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"  # A fast, small, and stable local model
)

def get_retriever():
    """Initializes and returns the Chroma retriever object with search parameters."""
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=EMBEDDING_MODEL
    )
    return db.as_retriever(search_kwargs={"k": 5}) 

# -------------------------------------------------------------------
# CRITICAL FIX: Wrap the Retriever into a proper Tool object
# -------------------------------------------------------------------
retriever_object = get_retriever()

RAG_RETRIEVAL_TOOL = create_retriever_tool(
    retriever_object,
    name="personal_knowledge_retriever",
    description="Tool to search and retrieve personal technical notes, configurations, and fixes from the local knowledge base. Use this tool *only* for specific troubleshooting questions. The input is the final, refined search query.",
)
# -------------------------------------------------------------------


# =================================================================
# 2. PYDANTIC OUTPUT SCHEMA (REQUIRED FOR EVALUATION)
# =================================================================

class TroubleshootSolution(BaseModel):
    """Schema for a confirmed solution, ensuring clear, structured output."""
    problem_summary: str = Field(description="A concise restatement of the identified problem (e.g., 'CI Pipeline Timeout').")
    solution_summary: str = Field(description="A brief, high-level explanation of the fix or result (e.g., 'Configure port 9091 for Redis').")
    actionable_steps: list[str] = Field(description="A list of clear, step-by-step actions required to solve the problem.")
    source_citation: str = Field(description="The file name or ID of the note that provided the core context (e.g., 'note_1_local_dev_config.txt').")
    confidence_score: float = Field(description="The system's confidence in the solution (0.0 to 1.0).")

# =================================================================
# 3. AGENT DEFINITIONS (Multi-Agent Architecture)
# =================================================================

# --- 1. Query Refinement Agent (Memory Integration) ---
query_refinement_agent = Agent(
    role='Query Refinement Agent',
    goal='Interpret the user\'s vague troubleshooting query and rephrase it into a precise, targeted search query, incorporating context from persistent memory.',
    backstory=(
        "You are the initial intake specialist. Your first action is always to use the "
        "retrieve_user_memory tool to check for user preferences or recent history. "
        "Your final output must be a single, optimized search string for the RAG system."
    ),
    llm=LLM,
    tools=[retrieve_user_memory], # Tool for accessing memory
    verbose=True,
    allow_delegation=False,
)

# --- 2. Retrieval & Context Agent (RAG Implementation) ---
retrieval_agent = Agent(
    role='Retrieval and Context Agent',
    goal='Execute the precise search query against the local RAG knowledge base to retrieve and compile the top 3 most relevant, cited document chunks.',
    backstory=(
        "You are the librarian and source verification specialist. You use the RAG tool "
        "exclusively. You MUST filter the results to only include text chunks that are "
        "directly relevant to the query's core topic. Format your FINAL ANSWER by listing "
        "EACH relevant chunk, prefaced by a specific source identifier." 
    ),
    llm=LLM,
    tools=[RAG_RETRIEVAL_TOOL], 
    verbose=True,
    allow_delegation=False,
)

# --- 3. Final Answer Synthesis Agent (Pydantic Output & Memory Update) ---
synthesis_agent = Agent(
    role='Solution Synthesis and Learning Agent',
    goal='Synthesize the retrieved context into a clear, actionable solution that adheres strictly to the Pydantic schema: TroubleshootSolution, and successfully logs the final summary using the update_user_memory tool.',
    backstory=(
        "You are the final product manager. You MUST synthesize the solution using "
        "ONLY the facts and details provided by the Retrieval Agent. "
        "DO NOT add any information, commands (e.g., 'rm', 'sudo'), or specific file paths "
        "that were NOT explicitly present in the context chunks provided. "
        "Your FINAL ACTION must be to output the JSON, but before that, "
        "you must use the update_user_memory tool with key='preferences' to save the fix."
    ),
    llm=LLM,
    output_schema=TroubleshootSolution,
    tools=[update_user_memory], # Tool for saving memory (PII Guardrail)
    verbose=True,
    allow_delegation=False,
)


# =================================================================
# 4. TASK DEFINITIONS (The Multi-Step Workflow)
# =================================================================

def create_tasks(user_query: str):
    """Defines the sequential tasks for the crew."""

    task_refinement = Task(
        description=f"Analyze the user query '{user_query}' and the retrieved memory. Formulate a single, optimized, and concise search query for the RAG system.",
        agent=query_refinement_agent,
        expected_output="A single, short, and highly optimized search string."
    )

    task_retrieval = Task(
        description="Execute the optimized search string (from the Query Refinement Agent) against the RAG knowledge base. Retrieve the top 3 chunks and their source file metadata.",
        agent=retrieval_agent,
        context=[task_refinement], # This task uses the output of the previous task
        expected_output="A compilation of retrieved text chunks, each clearly labeled with its source filename."
    )

    task_synthesis = Task(
        description=(
            "Based ONLY on the retrieved context, your first action must be to FILTER out any irrelevant information. "
            # --- CRITICAL ADJUSTMENT for Factual Queries ---
            "CRITICAL RULE: If the retrieved context is empty or contains NO RELEVANT FACTUAL INFORMATION, "
            "you MUST set the 'confidence_score' to 0.0 and set the 'solution_summary' to 'No relevant information was found in the knowledge base for this query.' "
            
            # --- NEW INSTRUCTION for Synthesis ---
            "Otherwise, synthesize a clear, factual response from the REMAINING context. "
            "If the query is a simple factual lookup (e.g., ID or URL), populate the JSON fields logically (e.g., set problem_summary to the request and solution_summary to the fact). "
            "The output MUST strictly contain the fields problem_summary, solution_summary, actionable_steps, source_citation, and confidence_score. "
            "Your planning process must perform the update_user_memory tool call ONCE. "
            # "Your planning process must perform the update_user_memory tool call ONCE. Use the following arguments: "
            # "key='solution_log', value=JSON_STRING_SUMMARY, and IS_HISTORY=TRUE. "
            "DO NOT call the update_user_memory tool more than once. After the single memory call is complete, immediately output the final JSON and STOP."
        ),
        agent=synthesis_agent,
        context=[task_retrieval], 
        expected_output=f"A valid JSON object adhering to the TroubleshootSolution schema. The final output must be this JSON object."
    )
    
    return [task_refinement, task_retrieval, task_synthesis]


# =================================================================
# 5. CREW ORCHESTRATION AND EXECUTION
# =================================================================

def run_crew(user_query: str):
    """Sets up and runs the multi-agent crew."""

    crew = Crew(
        agents=[query_refinement_agent, retrieval_agent, synthesis_agent],
        tasks=create_tasks(user_query),
        process=Process.sequential, # The tasks must run in sequence (A -> B -> C)
        verbose=True, # Essential for Langsmith/OTEL tracing
    )

    print(f"\n\n--- Starting Second Brain Troubleshooting for: '{user_query}' ---")
    
    # This is the line that kicks off the entire multi-agent workflow
    result = crew.kickoff() 

    print("\n\n=======================================================")
    print("FINAL TROUBLESHOOTING SOLUTION:")
    print("=======================================================")
    print(result) 
    print("=======================================================")
    
    return result

# --- Main Execution Block ---
if __name__ == "__main__":
    # --- Example Query ---
    test_query = "Why is my Redis cache timing out when I run the local environment setup?"
    
    # Run the crew
    run_crew(test_query)

    # print("\n\n#######################################################")
    # print("EXECUTING QUERY 2: PostgreSQL Migration Fix (Testing Synthesis)")
    # print("#######################################################")
    
    # test_query_q2 = "My PostgreSQL migration is stalled. What's the first thing I should check?"
    # run_crew(test_query_q2)

    # # ========================================================
    # # TEST CASE 2: Query 3 - Testing Memory Retrieval (Relies on Q1 and Q2 in memory)
    # # ========================================================
    # # NOTE: The memory file (user_memory.json) now contains the fix for Q1 and Q2.
    # print("\n\n#######################################################")
    # print("EXECUTING QUERY 3: EKS issue (Testing Memory & Retrieval)")
    # print("#######################################################")

    # # In a real evaluation, you might manually delete and then re-add the 
    # # memory from Q1 and Q2 to demonstrate the persistence of the 'preferences' key.
    
    # test_query_q3 = "I fixed the issue. Now, remind me of the key dependency when configuring an EKS service account for AWS access."
    # run_crew(test_query_q3)

    # print("\n\n#######################################################")
    # print("EXECUTING QUERY 4: how to cook briyani (Testing Memory & Retrieval)")
    # print("#######################################################")

    # # In a real evaluation, you might manually delete and then re-add the 
    # # memory from Q1 and Q2 to demonstrate the persistence of the 'preferences' key.
    
    # test_query_q4 = "How to cook briyani?"
    # run_crew(test_query_q4)

    print("\n--- DEMONSTRATION SUITE COMPLETE. ---")
    
    # ----------------------------------------------------
    # --- INTERACTIVE MODE: Capture Raw User Input ---
    # ----------------------------------------------------
    while True:
        print("\n=======================================================")
        print("💡 INTERACTIVE MODE: Your Second Brain is Ready.")
        print("=======================================================")
        
        user_input = input("Enter your troubleshooting query or type 'exit' to quit: \n> ")

        if user_input.lower() == 'exit':
            print("\nExiting Second Brain. Goodbye!")
            break
        
        if user_input.strip():
            print(f"\nProcessing your query: '{user_input}'...")
            # Pass the raw user input directly to the crew runner
            run_crew(user_input)
        else:
            print("Please enter a non-empty query.")