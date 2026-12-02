import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from chatbot.graph import graph
from chatbot.rag import delete_documents, ingest_pdf

load_dotenv()

EVAL_DIR = Path(__file__).parent / "eval"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def run_agent(agent, question, thread_id):
    run_id = uuid.uuid4()
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "tags": ["eval"],
        "run_name": "eval_turn",
        "run_id": run_id,
    }
    messages = agent.invoke({"messages": [HumanMessage(content=question)]}, config=config)["messages"]

    tools_used = [call["name"] for msg in messages if msg.type == "ai" for call in msg.tool_calls]
    contexts = []
    for msg in messages:
        if msg.type == "tool" and msg.name == "search_documents":
            try:
                contexts += [r["content"] for r in json.loads(msg.content).get("results", [])]
            except (json.JSONDecodeError, TypeError):
                pass

    return {"run_id": str(run_id), "answer": messages[-1].content, "tools_used": tools_used, "contexts": contexts}


def make_judge():
    client = AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.getenv("GROQ_API_KEY"))
    return llm_factory(os.getenv("RAGAS_JUDGE_MODEL", "openai/gpt-oss-120b"), client=client)


async def safe_score(metric, **inputs):
    try:
        result = await metric.ascore(**inputs)
        return result.value
    except Exception as e:
        print(f"    {metric.name} failed: {e}")
        return None


async def score_rows(rows):
    judge = make_judge()
    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    faithfulness = Faithfulness(llm=judge)
    relevancy = AnswerRelevancy(llm=judge, embeddings=embeddings)
    precision = ContextPrecision(llm=judge)
    recall = ContextRecall(llm=judge)

    for i, row in enumerate(rows, 1):
        print(f"  scoring {i}/{len(rows)}")
        question, answer, contexts, reference = row["question"], row["answer"], row["contexts"], row["reference"]

        row["answer_relevancy"] = await safe_score(relevancy, user_input=question, response=answer)
        if not contexts:
            row.update(faithfulness=None, context_precision=0.0, context_recall=0.0)
            continue

        row["faithfulness"] = await safe_score(
            faithfulness, user_input=question, response=answer, retrieved_contexts=contexts
        )
        row["context_precision"] = await safe_score(
            precision, user_input=question, reference=reference, retrieved_contexts=contexts
        )
        row["context_recall"] = await safe_score(
            recall, user_input=question, retrieved_contexts=contexts, reference=reference
        )


def send_scores_to_langsmith(rows):
    if not os.getenv("LANGSMITH_API_KEY"):
        return

    wait_for_all_tracers()
    client = Client()
    for row in rows:
        client.create_feedback(row["run_id"], key="right_tool", score=int(row["right_tool"]))
        for metric in METRICS:
            if row.get(metric) is not None:
                client.create_feedback(row["run_id"], key=metric, score=row[metric])
    print("scores attached to the eval runs in langsmith")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.json")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    data = json.loads(args.questions.read_text(encoding="utf-8"))
    questions = data["questions"][: args.limit]

    pdf_path = args.questions.parent / data["pdf"]
    thread_id = f"eval-{uuid.uuid4()}"
    ingest_pdf(pdf_path.read_bytes(), thread_id, pdf_path.name)
    agent = graph.compile()

    rows = []
    try:
        for i, item in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {item['question']}")
            result = run_agent(agent, item["question"], thread_id)
            expected = item.get("expected_tool")
            right_tool = expected in result["tools_used"] if expected else not result["tools_used"]
            rows.append({
                "question": item["question"],
                "reference": item.get("reference"),
                "expected_tool": expected,
                "right_tool": right_tool,
                **result,
            })
    finally:
        delete_documents(thread_id)

    print("\nscoring answers with ragas")
    asyncio.run(score_rows([row for row in rows if row["reference"]]))
    send_scores_to_langsmith(rows)

    df = pd.DataFrame(rows)
    df = df.reindex(columns=list(dict.fromkeys([*df.columns, *METRICS])))
    df.drop(columns=["contexts"]).to_csv(EVAL_DIR / "results.csv", index=False)

    print(f"\ntool choice: {df['right_tool'].sum()}/{len(df)} right")
    for _, row in df[~df["right_tool"]].iterrows():
        print(f"  expected {row['expected_tool']}, used {row['tools_used']}: {row['question']}")

    print("\nragas (pdf questions)")
    print(df[METRICS].astype(float).mean().round(3).to_string())
    print(f"\nper question results saved to {EVAL_DIR / 'results.csv'}")


if __name__ == "__main__":
    main()
