#!/bin/bash
echo "Deploying Kihan OS core..."
mkdir -p build && cd build
cmake .. && make
echo "Deployment completed successfully!"
