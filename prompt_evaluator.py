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
    articles_text += f"\n{'='*60}\n"
    articles_text += f"ARTICLE ID: {article['article_id']}\n"
    articles_text += f"TITLE: {article['title']}\n"
    articles_text += f"CONTENT: {article['content']}\n"
    articles_text += f"{'='*60}\n"

llama_prompt = f"{llama_basic_prompt}, Articles: {articles_text}"

GOOD_THRESHOLD = 35
BAD_THRESHOLD = 20

def evaluation(df):
    results = []
    for index, row in df.iterrows():
        question_id = row["question_id"]
        question_text = row["question"]
        correct_article_id = row["correct_article_id"]
        full_llama_prompt = f"{llama_prompt}\n\nQuestion: {question_text}"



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

results = evaluation(df_questions)
df_results = pd.DataFrame(results)

df_results.to_csv("evaluation_results.csv")

"""
good_responses = df_results[df_results["total_score"] >= GOOD_THRESHOLD]
if not good_responses.empty:
    good_responses = good_responses.sample(n=min(5, len(good_responses)))
else:
    good_responses = pd.DataFrame()
bad_responses = df_results[df_results["total_score"] <= BAD_THRESHOLD]
if not bad_responses.empty:
    bad_responses = bad_responses.sample(n=min(5, len(bad_responses)))
else:
    bad_responses = pd.DataFrame()
    

def adjustment():
    judge_response = claude_client.messages.create(
        model="claude-sonnet-4-20250514",  # Use Sonnet 4 for better evaluation
        max_tokens=500,
        messages=[
            {"role": "user", "content": ""}
        ]
    )
    judge_output = judge_response.content[0].text

"""


