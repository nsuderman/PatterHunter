#!/bin/bash

# Deploy script for GitHub Actions
# This script assumes you have SSH_PRIVATE secret set up in GitHub Actions

set -e  # Exit on any error

echo "Starting deployment..."

# Set up SSH key
mkdir -p ~/.ssh
echo "$SSH_PRIVATE" > ~/.ssh/deploy_key
chmod 600 ~/.ssh/deploy_key

# Add server's host key to known_hosts (replace with your server's IP/domain)
# ssh-keyscan -H your-server.com >> ~/.ssh/known_hosts

# SSH into server and deploy
ssh -i ~/.ssh/deploy_key -o StrictHostKeyChecking=no nate@your-server.com << EOF
  echo "Connected to server"

  # Navigate to your app directory
  cd /home/nate/code/prod/pattern

  # Get current HEAD before pull
  OLD_HEAD=$(git rev-parse HEAD)

  # Pull latest changes
  git pull origin main

  # Get new HEAD after pull
  NEW_HEAD=$(git rev-parse HEAD)

  # Activate virtual environment (if using one)
  # source venv/bin/activate

  # Reinstall dependencies to ensure new libraries are installed
  pip install --upgrade -r requirements.txt

  # Restart your application (if using systemd)
  # sudo systemctl restart your-app-service

  # Or run the script directly (uncomment if needed)
  # python motif_pattern_recognition.py &

  # Send deployment notification email with commit range
  python send_deployment_email.py "$OLD_HEAD" "$NEW_HEAD"

  echo "Deployment completed successfully"
EOF

echo "Deployment finished!"