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
ssh -i ~/.ssh/deploy_key -o StrictHostKeyChecking=no user@your-server.com << EOF
  echo "Connected to server"
  
  # Navigate to your app directory
  cd /path/to/your/app
  
  # Pull latest changes
  git pull origin main
  
  # Install/update dependencies (if using pip)
  # pip install -r requirements.txt
  
  # Restart your application (adjust based on your setup)
  # sudo systemctl restart your-app-service
  
  echo "Deployment completed successfully"
EOF

echo "Deployment finished!"