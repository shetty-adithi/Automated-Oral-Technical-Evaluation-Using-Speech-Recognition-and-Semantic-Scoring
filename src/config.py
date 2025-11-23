import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "os_interview_questions_dataset.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "outputs", "evaluation_results.csv")

# Column names (we use lowercase to be safe)
COLUMN_ID = "id"
COLUMN_QUESTION = "question"
COLUMN_ANSWER = "answer"
