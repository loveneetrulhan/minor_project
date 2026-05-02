# Stage 1: Builder - Install build dependencies and build artifacts
FROM python:3.11-slim-bookworm as builder

# Set environment variables
ENV PYTHONUNBUFFERED 1
ENV PYTHONDONTWRITEBYTECODE 1

# Install build dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Stage 2: Production - Create a lean image for deployment
FROM python:3.11-slim-bookworm as production

# Set environment variables
ENV PYTHONUNBUFFERED 1
ENV PYTHONDONTWRITEBYTECODE 1

# Install runtime dependencies (if any) - often fewer than build deps
# Here, we don't need gcc etc. for runtime unless there are specific C extensions
# that are not statically linked. For most Python libraries, the slim image is enough.
# If specific runtime libs are needed, add them here.
# E.g., RUN apt-get update && apt-get install -y --no-install-recommends libpq5 && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy only necessary files from the builder stage
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app /app

# Ensure correct permissions
RUN chmod -R a+rwx /app

# Expose the port Flask runs on
EXPOSE 5000

# Command to run the Flask application using Gunicorn for production
# Gunicorn is a production-ready WSGI HTTP Server.
# --bind 0.0.0.0:5000: Binds to all network interfaces on port 5000
# --workers: Number of worker processes (e.g., 2-4 x CPU cores). Adjust based on your server's CPU.
# --threads: Number of threads per worker (for I/O-bound tasks).
# --timeout: Worker timeout in seconds.
# 'src.inference.predict_engine:app': Points to the Flask app instance in predict_engine.py
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--threads", "4", "--timeout", "120", "src.inference.predict_engine:app"]
