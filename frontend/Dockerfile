FROM python:3.11-slim

# Working folder in container
WORKDIR /code

# Copy requirements first to use Docker layer cache
# (if requirements doesn't change, Docker won't reinstall)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the Streamlit app (app.py + .streamlit/config.toml)
COPY . .

# Streamlit port
EXPOSE 8501

# Talk to the backend service over the compose network (overridable)
ENV BACKEND_URL=http://backend:8000

# Running command when container starts
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
