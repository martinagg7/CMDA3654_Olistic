# Use Python 3.12
FROM python:3.12-slim

# Set the working directory
WORKDIR /app

# Install required Python libraries
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the dashboard files
COPY app.py .
COPY data_loader.py .
COPY tabs/ tabs/
COPY assets/ assets/
COPY data/final/ data/final/

# Expose the server port
EXPOSE 8080

# Run the dashboard using Gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "4", "--timeout", "120", "app:server"]