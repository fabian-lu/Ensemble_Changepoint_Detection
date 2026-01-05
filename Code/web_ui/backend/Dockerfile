FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy backend requirements first for better caching
COPY web_ui/backend/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire structural break analyzer project
COPY . ./structural_break_analyzer_project/

# Install the structural break analyzer package with core dependencies only
RUN cd ./structural_break_analyzer_project && \
    pip install numpy>=1.20.0 pandas>=1.3.0 scipy>=1.7.0 matplotlib>=3.3.0 \
    statsmodels>=0.12.0 ruptures && \
    pip install -e . --no-deps

# Create non-root user early
RUN useradd -m -u 1000 appuser

# Copy backend application code and set ownership
COPY --chown=appuser:appuser web_ui/backend/ .

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 5001

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:5001/api/health || exit 1

# Run application
CMD ["gunicorn", "--bind", "0.0.0.0:5001", "--workers", "4", "--timeout", "120", "app:app"]

