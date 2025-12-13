FROM jenkins/jenkins:lts

# switch to root user to install dependencies
USER root

# Install prerequisites and Docker
RUN apt-get udpate -y && \
    apt-get install -y apt-transport-https ca-certificates curl gnup software-properties-

# Add Jenkins user to the Docker group (create if it doesn't exist)
RUN groupadd -f docker && \
    usermod -aG docker jenkins

# Create the Docker directory and volume for DinD
RUN mkdir -p /var/lib/docker
VOLUME /var/lib/docker

# Switch back to the Jenkins user
USER jenkins
