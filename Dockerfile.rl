# Dockerfile.rl (Versão Final Traduzida)
FROM python:3.11-slim

# Define the working directory
WORKDIR /app

# 1. Copy dependencies file first
COPY requirements.txt .

# 2. Install Python dependencies (Includes Selenium and Stable Baselines3)
RUN pip install --no-cache-dir -r requirements.txt

# 3. Essential system packages (for curl healthcheck)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    curl && \
    rm -rf /var/lib/apt/lists/*
    
# 4. Copy the training scripts (Using the new English names)
COPY GroceryEnv.py /app/GroceryEnv.py
COPY GroceryEnvCurriculum.py /app/GroceryEnvCurriculum.py
COPY train_agent.py /app/train_agent.py
COPY evaluate_agent.py /app/evaluate_agent.py
# The SavingCallback.py is mapped via compose.yaml volume, but copying here ensures safety.
COPY SavingCallback.py /app/SavingCallback.py