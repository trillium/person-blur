#!/bin/sh
# git's GIT_ASKPASS helper: answers GitHub's prompts from AUTORESEARCH_GH_TOKEN, so the token is
# never in a remote URL, a command line or git's config.
case "$1" in
  Username*) echo x-access-token ;;
  *) printf '%s\n' "${AUTORESEARCH_GH_TOKEN:-}" ;;
esac
