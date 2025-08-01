# PenTRL Training Data API

A Flask API for storing and retrieving reinforcement learning training data.

## Features

- Store training runs with logs and checkpoints
- Retrieve training data with pagination
- Get detailed training run information
- Health checks and statistics

## API Endpoints

- `POST /training-data` - Store training data
- `GET /training-data` - Get all training runs
- `GET /training-data/<id>` - Get specific training run
- `GET /training-data/latest` - Get latest training run
- `GET /health` - Health check
- `GET /stats` - Database statistics

## Local Development

```bash
pip install -r requirements.txt
python endpoint.py
```

## Deployment

This app is configured for deployment on Render, Railway, Heroku, and other platforms. 