# PENNY dev container: Linux toolchain + CUDA toolkit (can compile but not execute on machine without NVIDIA GPU).
#
# The nvidia/cuda "devel" images have variants for amd64 and arm64, so this
# image is native on Apple Silicon. NVIDIA removes old tags after some time.
# If the build cannot find the tag, select a current "<version>-devel-ubuntu22.04"
# tag from https://hub.docker.com/r/nvidia/cuda/tags and change CUDA_TAG.
ARG CUDA_TAG=12.9.2-devel-ubuntu22.04
FROM nvidia/cuda:${CUDA_TAG}

ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive

# The package list is shared with scripts/setup_lambda.sh.
COPY scripts/packages.txt /tmp/packages.txt
RUN apt-get update \
 && grep -vE '^[[:space:]]*(#|$)' /tmp/packages.txt \
    | xargs apt-get install -y --no-install-recommends \
 && apt-get install -y --no-install-recommends sudo \
 && rm -rf /var/lib/apt/lists/* /tmp/packages.txt

# Open MPI does not run as root by default, so work as a normal user.
RUN groupadd --gid ${USER_GID} ${USERNAME} \
 && useradd --uid ${USER_UID} --gid ${USER_GID} --create-home --shell /bin/bash ${USERNAME} \
 && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
 && chmod 0440 /etc/sudoers.d/${USERNAME}

USER ${USERNAME}
