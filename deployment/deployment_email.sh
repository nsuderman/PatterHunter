#!/bin/bash
# Script to send deployment email via API using admin credentials

# Load environment variables
if [ -f ".env" ]; then
    # Robustly load .env values.
    # - Ignore full-line comments
    # - Strip inline comments (e.g. DB_HOST=example.com # 1.2.3.4)
    # - Skip blank lines
    export $(grep -vE '^\s*#' .env | sed -E 's/\s+#.*$//' | sed -E '/^\s*$/d' | xargs)
else
    echo "Error: .env file not found"
    exit 1
fi

# Check if admin credentials are set
if [ -z "$ADMIN_USER" ] || [ -z "$ADMIN_PASSWORD" ] || [ -z "$API_KEY" ]; then
    echo "Error: ADMIN_USER, ADMIN_PASSWORD, and API_KEY must be set in .env"
    exit 1
fi

# API base URL (adjust if needed)
API_BASE="http://tradepointstudio.com:4000"

# Function to get auth token
get_token() {
    local response=$(curl -s -X POST "$API_BASE/api/v1/auth/login" \
        -H "Content-Type: application/x-www-form-urlencoded" \
        -d "username=$ADMIN_USER&password=$ADMIN_PASSWORD")

    # Extract token from response
    local token=$(echo "$response" | grep -o '"access_token":"[^"]*' | cut -d'"' -f4)

    if [ -z "$token" ]; then
        echo "Error: Failed to get auth token"
        echo "Response: $response"
        exit 1
    fi

    echo "$token"
}

# Function to get deployment summary
get_deployment_summary() {
    local old_head=$1
    local new_head=$2

    if [ -n "$old_head" ] && [ -n "$new_head" ] && [ "$old_head" != "$new_head" ]; then
        # Show commits between old and new HEAD
        commits_raw=$(git log --oneline "$old_head..$new_head" 2>/dev/null)
        if [ -z "$commits_raw" ]; then
            commits="No new commits found"
        else
            commits=$(echo "$commits_raw" | awk '{print "- " substr($0, index($0,$2))}')
        fi

        changes_raw=$(git diff --stat "$old_head" "$new_head" 2>/dev/null)
        changes_summary=$(echo "$changes_raw" | while read -r line; do
            if [[ $line == *"|"* ]]; then
                file_name=$(echo "$line" | cut -d'|' -f1 | xargs)
                stats=$(echo "$line" | cut -d'|' -f2 | xargs)
                if [[ $stats == *+* ]] && [[ $stats == *-* ]]; then
                    plus=$(echo "$stats" | grep -o '+' | wc -l)
                    minus=$(echo "$stats" | grep -o '-' | wc -l)
                    echo "- $file_name: $plus additions, $minus deletions"
                elif [[ $stats == *+* ]]; then
                    plus=$(echo "$stats" | grep -o '+' | wc -l)
                    echo "- $file_name: $plus additions"
                elif [[ $stats == *-* ]]; then
                    minus=$(echo "$stats" | grep -o '-' | wc -l)
                    echo "- $file_name: $minus deletions"
                fi
            fi
        done)
        changes=$(echo "$changes_summary" | sed '/^$/d')
        if [ -z "$changes" ]; then
            changes="No file changes"
        fi
        commit_summary="Commits deployed:\n$commits"
    else
        # Fallback to latest commit
        commit_hash=$(git rev-parse HEAD 2>/dev/null | cut -c1-8)
        commit_message=$(git log -1 --pretty=%B 2>/dev/null)
        changes_raw=$(git show --stat HEAD 2>/dev/null)
        changes_summary=$(echo "$changes_raw" | while read -r line; do
            if [[ $line == *"|"* ]]; then
                file_name=$(echo "$line" | cut -d'|' -f1 | xargs)
                stats=$(echo "$line" | cut -d'|' -f2 | xargs)
                if [[ $stats == *+* ]] && [[ $stats == *-* ]]; then
                    plus=$(echo "$stats" | grep -o '+' | wc -l)
                    minus=$(echo "$stats" | grep -o '-' | wc -l)
                    echo "- $file_name: $plus additions, $minus deletions"
                elif [[ $stats == *+* ]]; then
                    plus=$(echo "$stats" | grep -o '+' | wc -l)
                    echo "- $file_name: $plus additions"
                elif [[ $stats == *-* ]]; then
                    minus=$(echo "$stats" | grep -o '-' | wc -l)
                    echo "- $file_name: $minus deletions"
                fi
            fi
        done)
        changes=$(echo "$changes_summary" | sed '/^$/d')
        if [ -z "$changes" ]; then
            changes="No file changes"
        fi
        commit_summary="Latest Commit:\n- $commit_hash: $commit_message"
    fi

    cat << EOF
🚀 $REPO_NAME Deployment Summary
==================================

Timestamp: $(date '+%Y-%m-%d %H:%M:%S')

$commit_summary

📊 File Changes Summary:
$changes

✅ $REPO_NAME deployment completed successfully!

This email shows exactly what was deployed in this update, including all commits and file modifications.
EOF
}

# Function to send email via API
send_email() {
    local token=$1
    local to_email=$2
    local subject=$3
    local body=$4

    # Create HTML body
    local html_body="<html><head><style>body { font-family: 'Courier New', monospace; font-size: 12px; }</style></head><body><pre>$body</pre></body></html>"

    # Escape for JSON
    html_body=$(echo "$html_body" | sed 's/"/\\"/g' | sed 's/$/\\n/' | tr -d '\n' | sed 's/\\n$//')

    local json_data="{\"to_emails\":[\"$to_email\"],\"subject\":\"$subject\",\"html_body\":\"$html_body\"}"

    local response=$(curl -s -X POST "$API_BASE/api/v1/admin/send-email" \
        -H "Authorization: Bearer $token" \
        -H "X-API-KEY: $API_KEY" \
        -H "Content-Type: application/json" \
        -d "$json_data")

    echo "$response"
}

# Main script
echo "Getting auth token..."
TOKEN=$(get_token)
echo "Token obtained successfully"

# Get repo name
REPO_NAME=$(git remote get-url origin 2>/dev/null | sed 's|.*/||' | sed 's/.git$//' 2>/dev/null || echo "Unknown Project")

echo "Generating deployment summary..."
BODY=$(get_deployment_summary "$1" "$2")

SUBJECT="$REPO_NAME Deployment Completed - $(date '+%Y-%m-%d %H:%M:%S')"

echo "Sending email to nate@tradepointstudio.com..."
RESPONSE=$(send_email "$TOKEN" "nate@tradepointstudio.com" "$SUBJECT" "$BODY")

echo "Response: $RESPONSE"

if echo "$RESPONSE" | grep -q "sent successfully"; then
    echo "Deployment email sent successfully!"
else
    echo "Failed to send email"
    exit 1
fi
