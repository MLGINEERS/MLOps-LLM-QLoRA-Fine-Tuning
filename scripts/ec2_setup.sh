#!/bin/bash
set -e

sudo apt-get update -y
sudo apt-get upgrade -y

curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker ubuntu

sudo apt-get install -y unzip curl
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip -q awscliv2.zip
sudo ./aws/install

echo "Log out and back in so the docker group membership is applied."
echo "Then register this machine as a GitHub self-hosted runner:"
echo "  GitHub repository -> Settings -> Actions -> Runners -> New self-hosted runner -> Linux"
echo "  run the displayed download/config commands, then: sudo ./svc.sh install && sudo ./svc.sh start"
