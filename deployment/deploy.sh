#!/bin/bash

# Deploy script for GitHub Actions - runs on the server

echo "Starting deployment process..."

# Check if the app directory exists
if [ ! -d "/home/nate/code/prod/pattern" ]; then
  echo "Directory does not exist, cloning repository..."
  git clone git@github.com:nsuderman/PatterHunter.git /home/nate/code/prod/pattern
else
  echo "Directory exists, proceeding with update..."
fi

# Navigate to your app directory
echo "Navigating to app directory..."
cd /home/nate/code/prod/pattern

# Get current HEAD before pull
echo "Capturing current git state..."
OLD_HEAD=$(git rev-parse HEAD 2>/dev/null || echo "")

# Clean and pull latest changes
echo "Cleaning local changes and pulling latest changes from GitHub..."
git clean -fd  # Remove untracked files
git reset --hard HEAD  # Reset any local changes
git pull origin main

# Get new HEAD after pull
echo "Capturing updated git state..."
NEW_HEAD=$(git rev-parse HEAD)

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
  echo "Creating Python 3.10 virtual environment..."
  python3.10 -m venv .venv
else
  echo "Virtual environment already exists..."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Install/update dependencies in background
echo "Installing/updating dependencies in background..."
pip install --upgrade -r requirements.txt &

# Send deployment notification email
echo "Sending deployment notification email..."
chmod +x deployment/deployment_email.sh
bash deployment/deployment_email.sh "$OLD_HEAD" "$NEW_HEAD"

echo "Deployment process completed successfully!"