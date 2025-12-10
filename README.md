# capstone_ai_thamarai

## 🧠 Second Brain: Multi-Agent RAG Troubleshooting System

This project implements a **Multi-Agent RAG (Retrieval-Augmented Generation) system** designed to act as a "Second Brain" for developers. It synthesizes complex troubleshooting solutions from private, unstructured knowledge bases (notes, logs, and meeting decisions).

The system uses **CrewAI** for agent orchestration and **Gemini Flash/Pro** for reasoning, with strict **Pydantic validation** and **RAG fidelity checks** to ensure high-quality, non-hallucinated, and structured output.

---

## 🛠️ Architecture and Components

The solution is built around a powerful three-agent crew process:

### 1\. Query Refinement Agent (Input Pre-Processing)

- **Role:** Analyzes the user's natural language query (e.g., "It's stalled") and checks **Persistent Memory** for relevant context (e.g., past fixes).
- **Output:** A single, optimized search string for the RAG system (e.g., "PostgreSQL migration stalled troubleshooting first steps").

### 2\. Retrieval & Context Agent (RAG Implementation)

- **Role:** Executes the refined search query against the **Vector Store (ChromaDB)**. It acts as a **Source Gatekeeper**.
- **Fidelity Logic:** Retrieves all relevant chunks, explicitly **filters out irrelevant context** (e.g., ignores Redis notes when asked about PostgreSQL), and passes **only factual, cited text** to the next agent.

### 3\. Solution Synthesis & Learning Agent (Final Output & Memory)

- **Role:** Synthesizes the final troubleshooting answer based **ONLY** on the provided context chunks.
- **Key Functions:**
  - **Pydantic Validation:** Formats the entire solution into the strict `TroubleshootSolution` schema.
  - **Learning:** Calls the custom **`update_user_memory`** tool once to store the core fix for future retrieval.

---

## 📋 Technical Requirements & Proof of Success

### 1\. Structured Output (Pydantic Validation)

The system uses the `TroubleshootSolution` schema to ensure every output is structured, machine-readable JSON. The successful structural validation confirms zero hallucination regarding the output format.

| Field              | Description                       | Proof            |
| :----------------- | :-------------------------------- | :--------------- |
| `problem_summary`  | Concise statement of the issue.   | **Validated ✔️** |
| `solution_summary` | High-level overview of the fix.   | **Validated ✔️** |
| `actionable_steps` | Step-by-step instructions.        | **Validated ✔️** |
| `confidence_score` | System's confidence (0.0 to 1.0). | **Validated ✔️** |

### 2\. RAG Fidelity and Hallucination Prevention

To prove the solution is factual and not hallucinated, strict constraints were implemented:

- **Constraint 1:** The Synthesis Agent is strictly instructed to use **ONLY** the text retrieved by the Retrieval Agent.
- **Proof:** The final evaluation achieved a **High Semantic Similarity Score** across all tests, proving the synthesized solution directly aligns with the factual ground truth from the knowledge base.

### 3\. Persistent Memory Integration

The custom `update_user_memory` tool successfully demonstrates both contextual and permanent learning.

- **Learning:** The Synthesis Agent saves the final fix (e.g., the EKS dependency or the Redis port fix) into the **user's memory**.
- **Contextual Test:** The Query Refinement Agent successfully ignores irrelevant memory when the context switches to a new topic (e.g., ignoring the PostgreSQL fix when asked about EKS).

---

## 📈 Evaluation Benchmark and Results

The system was tested against a benchmark designed to challenge RAG Fidelity, memory, and structural output.

| Query ID | Theme                        | Key Requirement Demonstrated                           |
| :------- | :--------------------------- | :----------------------------------------------------- |
| **Q1**   | Redis Timeout                | **Memory Write & Filtering**                           |
| **Q2**   | PostgreSQL Migration Stalled | **RAG Fidelity & Conditional Logic**                   |
| **Q3**   | EKS Service Account Access   | **Contextual Filtering (Ignoring Irrelevant History)** |

### Automated Evaluation Summary

| Metric                   | Result        | Confirmation                                                         |
| :----------------------- | :------------ | :------------------------------------------------------------------- |
| **Structural Integrity** | **100% Pass** | Every output was valid JSON against the Pydantic Schema.             |
| **RAG Fidelity**         | **100% Pass** | Semantic Similarity to Ground Truth was achieved across all queries. |

---

## 🔗 Setup and Execution

### Prerequisites

- Python 3.10+
- A valid **Google GenAI API Key** (set as an environment variable).

### Installation

1.  Clone the repository and set up the environment:
    ```bash
    git clone [YOUR REPO URL]
    cd capstone_ai_thamarai
    uv venv
    source venv/bin/activate
    ```
2.  Install dependencies (including CrewAI, LangChain, and evaluation libraries):

    ```bash
    uv pip install -U pydantic==2.5.3 langchain langchain-core langchain-community langchain-chroma langchain-google-genai crewai
    uv pip install --upgrade opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp
    uv pip install 'pydantic-evals[logfire]'
    uv pip install pydantic-evals
    pip install sentence-transformers
    pip install unstructured
    ```

### Running the System (Final Trace Generation)

1.  **Ingest Knowledge Base:**
    ```bash
    python data_ingestion.py
    ```
2.  **Run Evaluation:** (Generates the full trace logs and the final summary table)

    ```bash
    python tests/evaluation_rag.py
    ```

    _Note: This command runs three tests and provides the final 100% successful evaluation table._

3.  **Run Second Brain:** (Runs the second brain which uses crew ai and three agents mentioned above)
    ```bash
    python second_brain.py
    ```
