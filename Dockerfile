FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
 
WORKDIR /app
 
# Install git so the container can push generated graphs/tables back to GitLab
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
 
# Install Python dependencies (leave torch out of requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
 
# Copy your script and the data/ directory into /app
COPY . .
 
# Fail fast at build time if the dataset folders are missing
RUN ls -lh /app/data/final_project/bankruptcy/train \
    && ls -lh /app/data/final_project/bankruptcy/sample
 
CMD ["python", "-u", "bankruptcy_prediction.py"]

