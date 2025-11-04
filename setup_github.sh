#!/bin/bash

# Setup script for creating a GitHub repository for json_deduplicate

set -e

echo "🚀 Setting up GitHub repository for JSON Deduplicate"
echo "=================================================="
echo ""

# Check if git is initialized
if [ ! -d ".git" ]; then
    echo "❌ Git not initialized. Please run: git init"
    exit 1
fi

# Check if there are uncommitted changes
if [ -n "$(git status --porcelain)" ]; then
    echo "📝 Staging files..."
    git add .
    echo ""
    echo "💬 Enter commit message (or press Enter for default):"
    read -r commit_msg
    if [ -z "$commit_msg" ]; then
        commit_msg="Initial commit: JSON deduplication system"
    fi
    git commit -m "$commit_msg"
    echo "✅ Changes committed"
    echo ""
fi

# Check if remote already exists
if git remote get-url origin 2>/dev/null; then
    echo "⚠️  Remote 'origin' already exists:"
    git remote get-url origin
    echo ""
    echo "Do you want to update it? (y/n)"
    read -r update_remote
    if [ "$update_remote" != "y" ]; then
        echo "Skipping remote setup."
        exit 0
    fi
fi

echo "📋 GitHub Repository Setup"
echo "=========================="
echo ""
echo "1. Create a new repository on GitHub:"
echo "   - Go to: https://github.com/new"
echo "   - Repository name: json-deduplicate (or your preferred name)"
echo "   - Description: Semantic JSON deduplication and merging system"
echo "   - Choose Public or Private"
echo "   - DO NOT initialize with README, .gitignore, or license"
echo ""
echo "2. After creating the repository, enter the repository URL:"
echo "   Format: https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git"
echo "   Or: git@github.com:YOUR_USERNAME/YOUR_REPO_NAME.git"
echo ""
read -r repo_url

if [ -z "$repo_url" ]; then
    echo "❌ No URL provided. Exiting."
    exit 1
fi

# Add remote
echo ""
echo "🔗 Adding remote origin..."
git remote add origin "$repo_url" 2>/dev/null || git remote set-url origin "$repo_url"
echo "✅ Remote added: $repo_url"
echo ""

# Set default branch to main (if not already)
current_branch=$(git branch --show-current 2>/dev/null || echo "main")
if [ "$current_branch" != "main" ]; then
    echo "🔄 Renaming branch to main..."
    git branch -M main 2>/dev/null || true
fi

echo "📤 Ready to push to GitHub!"
echo ""
echo "To push, run:"
echo "  git push -u origin main"
echo ""
echo "Or push automatically now? (y/n)"
read -r push_now

if [ "$push_now" = "y" ]; then
    echo ""
    echo "📤 Pushing to GitHub..."
    git push -u origin main
    echo ""
    echo "✅ Successfully pushed to GitHub!"
    echo "🌐 Your repository is now live at:"
    echo "   $(echo $repo_url | sed 's/\.git$//')"
else
    echo ""
    echo "📝 When ready, run: git push -u origin main"
fi

echo ""
echo "✨ Setup complete!"

