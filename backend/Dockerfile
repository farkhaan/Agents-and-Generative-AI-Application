FROM python:3.11-slim

# Working folder in container
WORKDIR /code

#SSL certificates
RUN apt-get update && \
    apt-get install -y ca-certificates openssl && \
    update-ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements to use Docker cache
# (if requirements is not change, Docker won't reinstall)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all code app
COPY ./app ./app
#COPY ./tests ./tests
COPY ./models_pkl /models

# Port app
EXPOSE 8000

# Running command when container start
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]