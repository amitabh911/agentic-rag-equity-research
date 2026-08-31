"""
eval/run_eval.py

Runs a small set of test questions through the full agentic graph, then
scores each answer with Ragas metrics:
  - Faithfulness: is the answer actually grounded in what was retrieved,
    or did the model add unsupported claims? (hallucination check)
  - Answer Relevancy: does the answer actually address the question asked?

Both metrics are reference-free (no hand-written "correct answer" needed),
which is why they're the standard first pass for evaluating a RAG pipeline.

Uses our existing Groq LLM as the judge and the local HuggingFace embedding
model for answer_relevancy - so this stays free, same as the rest of the
project.
"""

import os
import sys
import csv
from dotenv import load_dotenv

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from graph.build_graph import ask_with_state

from langchain_groq import ChatGroq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain_huggingface import HuggingFaceEmbeddings

from ragas import SingleTurnSample, EvaluationDataset, evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

load_dotenv()

# A small but deliberately varied test set - one question per source type,
# plus one multi-source question, so the eval covers the whole system.
TEST_QUESTIONS = [
    "What are TCS's key risk factors?",                                  # docs only
    "Which company had the highest net profit in Q2FY25?",               # sql only
    "Any recent news on Infosys?",                                       # web only
    "What are TCS's key risk factors, and how does that compare to their latest quarterly net profit trend?",  # multi-source
]


def flatten_context(retrieved: dict) -> list:
    """Turns our {"docs": [...], "sql": [...], "web": [...]} retrieval dict
    into the flat list of context strings Ragas expects."""
    contexts = []
    for source, results in retrieved.items():
        for r in results:
            contexts.append(r["text"])
    return contexts if contexts else ["(no context retrieved)"]


def run_eval():
    # Judge LLM - reuse our existing Groq setup
    judge_llm = LangchainLLMWrapper(
        ChatGroq(model="openai/gpt-oss-120b", api_key=os.getenv("GROQ_API_KEY"), temperature=0)
    )
    # Judge embeddings - reuse the same local model as our doc retrieval
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    )

    faithfulness = Faithfulness(llm=judge_llm)
    answer_relevancy = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings, strictness=1)

    samples = []
    print("Running test questions through the agent...\n")
    for q in TEST_QUESTIONS:
        print(f"  -> {q}")
        state = ask_with_state(q)
        contexts = flatten_context(state["retrieved"])
        samples.append(SingleTurnSample(
            user_input=q,
            response=state["answer"],
            retrieved_contexts=contexts,
        ))

    dataset = EvaluationDataset(samples=samples)
    print("\nScoring with Ragas (faithfulness, answer_relevancy)...\n")
    results = evaluate(dataset=dataset, metrics=[faithfulness, answer_relevancy])

    df = results.to_pandas()
    print(df[["user_input", "faithfulness", "answer_relevancy"]])

    out_path = os.path.join(os.path.dirname(__file__), "results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved full results to {out_path}")

    print(f"\nAverage faithfulness:      {df['faithfulness'].mean():.3f}")
    print(f"Average answer_relevancy:  {df['answer_relevancy'].mean():.3f}")


if __name__ == "__main__":
    run_eval()
