# Monitoring

This folder sets up monitoring for the API using Prometheus and Grafana.

## What it does
- The API shows live numbers on its /metrics page: requests, errors, predictions, and prediction time.
- Prometheus reads these numbers every 5 seconds and saves them over time.
- Grafana shows them as graphs on a dashboard.

## How to run it

1. Start the API from the project folder:
   uv run uvicorn api.api:app --port 8000

2. Download and start Prometheus, using the config file in this folder:
   curl -L -O https://github.com/prometheus/prometheus/releases/download/v3.17.0/prometheus-3.17.0.linux-amd64.tar.gz
   tar xzf prometheus-3.17.0.linux-amd64.tar.gz
   cd prometheus-3.17.0.linux-amd64
   ./prometheus --config.file=~/MLOps-Final-project/monitoring/prometheus.yml
   Prometheus runs at http://localhost:9090

3. Download and start Grafana:
   curl -L -O https://dl.grafana.com/oss/release/grafana-13.4.1.linux-amd64.tar.gz
   tar xzf grafana-13.4.1.linux-amd64.tar.gz
   cd grafana-13.4.1
   ./bin/grafana server
   Grafana runs at http://localhost:3000 (login: admin / admin)

4. In Grafana, add Prometheus as a data source with the URL http://localhost:9090.
   Then make a dashboard with these queries:
   - api_requests_total
   - api_errors_total
   - model_predictions_total
   - prediction_time_seconds_sum / prediction_time_seconds_count
   - model_positive_probability_sum / model_positive_probability_count
