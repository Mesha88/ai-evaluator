import csv
import os
import json
import requests
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
import anthropic
API_KEY = os.environ["API_KEY"]
claude_client = anthropic.Anthropic(api_key=API_KEY)
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}


MODEL = "llama3.1"
OLLAMA_URL = "http://localhost:11434/api/generate"

df_articles = pd.read_csv('hotel_articles.csv')
df_questions = pd.read_csv("test_questions.csv")


with open ("hotel_articles.csv", "r", encoding = "utf-8") as articles:
    parsed = csv.DictReader(articles)
    data = list(parsed)

with open("evaluation_framework.txt", "r", encoding= "utf-8") as framework:
    fm = framework.read()

with open("llama_prompt.txt", "r", encoding= "utf-8") as prompt:
    llama_basic_prompt = prompt.read()

with open("judge_prompt.txt","r", encoding="utf-8") as prompt2:
    judge_basic_prompt = prompt2.read()


articles_text = ""
for article in data:

    articles_text += f"ARTICLE ID: {article['article_id']}\n"
    articles_text += f"TITLE: {article['title']}\n"
    articles_text += f"CONTENT: {article['content']}\n"


llama_prompt = f"{llama_basic_prompt}, Articles: {articles_text}"

GOOD_THRESHOLD = 35
BAD_THRESHOLD = 20


def evaluation(df,previous_results=None):
    results = []
    if previous_results is not None:
        examples_csv = previous_results.to_csv(index=False)
        llama_prompt_with_examples = llama_prompt + "\n\nPREVIOUS RESULTS:\n" + examples_csv
    else:
        llama_prompt_with_examples = llama_prompt
    for index, row in df.iterrows():
        question_id = row["question_id"]
        question_text = row["question"]
        correct_article_id = row["correct_article_id"]
        full_llama_prompt = f"{llama_prompt_with_examples}\n\nQuestion: {question_text}"



        llama_response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": full_llama_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 300
                }
            }
        )
        llama_output = llama_response.json().get("response", "No response field found")

        full_judge_prompt = "\n\nSystem: " + judge_basic_prompt + " \n\nHuman: Question id: " + str(question_id) + ", Question: " + question_text + ", Correct article id: " + str(correct_article_id) + ", LLM answer: " + llama_output + ", Evaluation framework: " + fm + ", Article: " + articles_text + "\n\nAssistant:"
        judge_response = claude_client.messages.create(
            model="claude-sonnet-4-20250514",  # Use Sonnet 4 for better evaluation
            max_tokens=500,
            messages=[
                {"role": "user", "content": full_judge_prompt}
            ]
        )
        judge_output = judge_response.content[0].text
        #print("Groq response:", grog_response.json())
        print(judge_output)
        try:
            scores = json.loads(judge_output)
            retrieval_accuracy = scores['retrieval_accuracy']
            factual_correctness = scores['factual_correctness']
            conciseness = scores['conciseness']
            professionalism = scores['professionalism']
            total_score = scores['total_score']
            comment = scores['comment']
        except:
            retrieval_accuracy = 0
            factual_correctness = 0
            conciseness = 0
            professionalism = 0
            total_score = 0
            comment = "Error parsing response"

        results.append({
            "question": question_text,
            "answer": llama_output,
            "correct_article_id": correct_article_id,
            "retrieval_accuracy": retrieval_accuracy,
            "factual_correctness": factual_correctness,
            "conciseness": conciseness,
            "professionalism": professionalism,
            "total_score": total_score,
            "comment": comment
        })
    return results

try:
    previous_results = pd.read_csv("evaluation_results.csv")
    good_examples = previous_results[previous_results["total_score"] >= 35]
    bad_examples = previous_results[previous_results["total_score"] <= 30]
    if not good_examples.empty:
        good_examples = good_examples.sample(n=min(5, len(good_examples)))
    if not bad_examples.empty:
        bad_examples = bad_examples.sample(n=min(5, len(bad_examples)))

    examples = pd.concat([good_examples, bad_examples], ignore_index=True)

except FileNotFoundError:
    examples = None

results = evaluation(df_questions)
df_results = pd.DataFrame(results)

df_results.to_csv("evaluation_results.csv")

def improve_prompt(current_prompt, results_df):
    analysis_prompt = f"""You are a prompt engineer. Analyze these evaluation results and suggest improvements to the LLM prompt.

    CURRENT PROMPT:
    {current_prompt}

    EVALUATION RESULTS (CSV):
    {results_df.to_csv(index=False)}

    STATISTICS:
    - Average score: {results_df['total_score'].mean():.2f}/40
    - Questions below 30: {len(results_df[results_df['total_score'] < 30])}
    - Most common issues: {results_df['comment'].value_counts().head(3).to_dict()}

    Analyze the results and provide:
    1. What is Llama doing wrong most often?
    2. How should the prompt be rewritten to fix these issues?
    3. Output ONLY the new improved prompt text (no explanations, just the prompt itself)
    """

    response = claude_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[{"role": "user", "content": analysis_prompt}]
    )
    improved_prompt = response.content[0].text
    with open("llama_prompt.txt", "w", encoding="utf-8") as f:
        f.write(improved_prompt)

improve_prompt(llama_basic_prompt, df_results)