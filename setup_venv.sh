#!/bin/bash
# Setup script for CircuitSense-thinking virtual environment

set -e

echo "Setting up virtual environment for CircuitSense-thinking..."

# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# Set PYTHONPATH
export PYTHONPATH=.

echo ""
echo "Virtual environment setup complete!"
echo "To activate: source .venv/bin/activate"
echo "PYTHONPATH is set to: $PYTHONPATH"

